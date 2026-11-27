"""Flower ClientApp (SuperNode) tai su dung PlantVillageClient va FedProx/ProxHooks tu src/."""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.app import Context
from flwr.client import ClientApp

try:
    from flower_deploy.runtime_support import (
        append_jsonl,
        configure_stdio,
        ensure_project_root,
        machine_id,
        ndarrays_nbytes,
        resolve_path,
        utc_now_iso,
    )
except ModuleNotFoundError:
    from runtime_support import (
        append_jsonl,
        configure_stdio,
        ensure_project_root,
        machine_id,
        ndarrays_nbytes,
        resolve_path,
        utc_now_iso,
    )


def client_fn(context: Context):
    """Build a Flower Client from --node-config (`client-id`, `partition-dir`, `seed`, optional `dataset-root`, `log-dir`)."""
    configure_stdio()
    root = ensure_project_root(context)

    from src.federated.client_app import FlowerClientAdapter, PlantVillageClient

    node_cfg = dict(context.node_config or {})
    run_cfg = dict(context.run_config or {})

    if "client-id" not in node_cfg:
        raise ValueError("Missing required 'client-id' in --node-config")
    if "partition-dir" not in node_cfg:
        raise ValueError("Missing required 'partition-dir' in --node-config")

    client_id = int(node_cfg["client-id"])
    partition_dir = resolve_path(node_cfg["partition-dir"], root)
    default_dataset = partition_dir.parent / f"images_client_{client_id:02d}"
    dataset_root = resolve_path(node_cfg["dataset-root"], root) if node_cfg.get("dataset-root") else default_dataset

    seed = int(node_cfg.get("seed", run_cfg.get("seed", 42)))
    batch_size = int(node_cfg.get("batch-size", run_cfg.get("batch-size", 32)))
    lr = float(node_cfg.get("learning-rate", run_cfg.get("learning-rate", 0.01)))
    local_epochs = int(node_cfg.get("local-epochs", run_cfg.get("local-epochs", 1)))
    require_real_data = bool(node_cfg.get("require-real-data", run_cfg.get("require-real-data", True)))
    log_dir = resolve_path(node_cfg.get("log-dir", run_cfg.get("log-dir", "tmp/flower_deploy_logs")), root)
    log_file = log_dir / f"client_{client_id:02d}_run_{context.run_id}.jsonl"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    core = PlantVillageClient(
        client_id=client_id,
        partition_dir=partition_dir,
        dataset_root=dataset_root,
        batch_size=batch_size,
        lr=lr,
        local_epochs=local_epochs,
        seed=seed,
        smoke=False,
        require_real_data=require_real_data,
        proximal_mu=float(run_cfg.get("proximal-mu", 0.0)),
    )

    class _LoggedDeployClient(FlowerClientAdapter):
        def fit(self, parameters: list[np.ndarray], config: dict[str, Any]):
            t0 = time.perf_counter()
            bytes_down = ndarrays_nbytes(parameters)
            if "proximal_mu" not in config and "proximal-mu" in run_cfg:
                config = {**config, "proximal_mu": float(run_cfg["proximal-mu"])}
            proximal_mu = float(config.get("proximal_mu", self.core.proximal_mu))

            updated_ndarrays, num_examples, metrics = super().fit(parameters, config)
            duration_s = round(time.perf_counter() - t0, 3)
            bytes_up = ndarrays_nbytes(updated_ndarrays)
            round_num = int(config.get("round", metrics.get("round", 1)))

            append_jsonl(
                log_file,
                {
                    "timestamp_utc": utc_now_iso(),
                    "run_id": int(context.run_id),
                    "node_id": int(context.node_id),
                    "client_id": int(client_id),
                    "machine_id": machine_id(),
                    "round": round_num,
                    "algorithm": "fedprox" if proximal_mu > 0.0 else "fedavg",
                    "proximal_mu": proximal_mu,
                    "local_epochs": int(metrics.get("local_epochs", local_epochs)),
                    "num_examples": int(num_examples),
                    "local_train_duration_s": duration_s,
                    "bytes_downloaded": int(bytes_down),
                    "bytes_uploaded": int(bytes_up),
                    "recv_hash": str(metrics.get("parent_model_hash", "")),
                    "send_hash": str(metrics.get("hash", "")),
                    "update_norm": float(metrics.get("sent_update_norm", 0.0)),
                    "data_mode": str(metrics.get("data_mode", "")),
                },
            )
            return updated_ndarrays, num_examples, metrics

    return _LoggedDeployClient(core).to_client()


app = ClientApp(client_fn=client_fn)
