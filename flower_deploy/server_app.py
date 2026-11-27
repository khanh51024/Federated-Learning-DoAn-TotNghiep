"""Flower ServerApp (SuperLink) tai su dung MobileNetV3-Small, DataLoader va evaluate() tu src/."""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from flwr.app import Context
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from torch.utils.data import DataLoader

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


class _LoggedDeployFedAvg(FedAvg):
    """FedAvg mo rong de do chinh xac thoi gian vong va byte truyen len/xuong theo tung node_id."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._round_start: dict[int, float] = {}
        self._round_down: dict[int, dict[str, Any]] = {}
        self._round_fit: dict[int, dict[str, Any]] = {}

    def configure_fit(self, server_round, parameters, client_manager):
        self._round_start[server_round] = time.perf_counter()
        down_tensors = ndarrays_nbytes(parameters_to_ndarrays(parameters))
        down_wire = sum(len(t) for t in parameters.tensors)
        pairs = super().configure_fit(server_round, parameters, client_manager)
        self._round_down[server_round] = {
            "bytes_down_per_node": int(down_tensors),
            "wire_down_per_node": int(down_wire),
            "dispatched_node_ids": [str(proxy.cid) for proxy, _ in pairs],
        }
        return pairs

    def aggregate_fit(self, server_round, results, failures):
        t_start = self._round_start.get(server_round, time.perf_counter())
        responding_nodes: list[str] = []
        client_ids: list[Any] = []
        num_examples_by_node: dict[str, int] = {}
        bytes_up_by_node: dict[str, int] = {}
        wire_up_by_node: dict[str, int] = {}

        for proxy, fit_res in results:
            node_id = str(proxy.cid)
            responding_nodes.append(node_id)
            if "client_id" in fit_res.metrics:
                client_ids.append(int(fit_res.metrics["client_id"]))
            num_examples_by_node[node_id] = int(fit_res.num_examples)
            bytes_up_by_node[node_id] = ndarrays_nbytes(parameters_to_ndarrays(fit_res.parameters))
            wire_up_by_node[node_id] = sum(len(t) for t in fit_res.parameters.tensors)

        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        self._round_fit[server_round] = {
            "responding_node_ids": responding_nodes,
            "client_ids": client_ids,
            "num_examples_by_node": num_examples_by_node,
            "bytes_up_by_node": bytes_up_by_node,
            "wire_up_by_node": wire_up_by_node,
            "fit_duration_s": round(time.perf_counter() - t_start, 3),
            "failures": len(failures),
        }
        return aggregated_parameters, aggregated_metrics


def server_fn(context: Context) -> ServerAppComponents:
    """Build a Flower ServerAppComponents configured from run_config."""
    configure_stdio()
    root = ensure_project_root(context)

    from src.centralized.evaluate import evaluate
    from src.data.plantvillage import PlantVillageDataset
    from src.model.mobilenetv3 import compute_model_hash, create_model, get_parameters, set_parameters

    cfg = dict(context.run_config or {})
    num_rounds = int(cfg.get("num-server-rounds", 5))
    local_epochs = int(cfg.get("local-epochs", 1))
    proximal_mu = float(cfg.get("proximal-mu", 0.0))
    min_fit_clients = int(cfg.get("min-fit-clients", 2))
    min_available_clients = int(cfg.get("min-available-clients", min_fit_clients))
    seed = int(cfg.get("seed", 42))
    eval_batch_size = int(cfg.get("eval-batch-size", 64))
    pretrained_init = bool(cfg.get("pretrained-init", False))
    require_real_data = bool(cfg.get("require-real-data", True))

    partition_dir = resolve_path(cfg.get("partition-dir", "tmp/flower_mini/partition"), root)
    eval_dataset_root = resolve_path(cfg.get("eval-dataset-root", partition_dir.parent / "images_eval"), root)
    log_dir = resolve_path(cfg.get("log-dir", "tmp/flower_deploy_logs"), root)
    server_log = log_dir / f"server_run_{context.run_id}.jsonl"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    val_csv = partition_dir / "global_val.csv"
    if not val_csv.is_file():
        raise FileNotFoundError(f"Missing server validation manifest (must come from val, not test): {val_csv}")

    val_ds = PlantVillageDataset(
        val_csv,
        dataset_root=eval_dataset_root,
        is_train=False,
        require_real_images=require_real_data,
    )
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_model = create_model(num_classes=38, pretrained=pretrained_init).to(device)
    state_keys = list(get_parameters(eval_model).keys())
    initial_params = ndarrays_to_parameters([v.cpu().numpy() for v in get_parameters(eval_model).values()])
    criterion = nn.CrossEntropyLoss()

    strategy_holder: dict[str, _LoggedDeployFedAvg] = {}

    def evaluate_fn(server_round: int, parameters: list[np.ndarray], _config: dict[str, Any]):
        weights_dict = {k: torch.from_numpy(p) for k, p in zip(state_keys, parameters)}
        set_parameters(eval_model, weights_dict)
        metrics = evaluate(eval_model, val_loader, criterion, device=device, num_classes=38)

        strat = strategy_holder["strategy"]
        down_info = strat._round_down.get(server_round, {})
        fit_info = strat._round_fit.get(server_round, {})
        t_start = strat._round_start.get(server_round)
        round_duration_s = round(time.perf_counter() - t_start, 3) if t_start is not None else 0.0

        responding_nodes = fit_info.get("responding_node_ids", [])
        bytes_down_per_node = int(down_info.get("bytes_down_per_node", 0))
        bytes_up_by_node = fit_info.get("bytes_up_by_node", {})
        num_examples_by_node = fit_info.get("num_examples_by_node", {})

        record = {
            "timestamp_utc": utc_now_iso(),
            "run_id": int(context.run_id),
            "round": int(server_round),
            "algorithm": "fedprox" if proximal_mu > 0.0 else "fedavg",
            "proximal_mu": float(proximal_mu),
            "init": "imagenet" if pretrained_init else "scratch",
            "server_machine_id": machine_id(),
            "responding_node_ids": responding_nodes,
            "client_ids": fit_info.get("client_ids", []),
            "num_examples_by_node": num_examples_by_node,
            "total_examples": int(sum(num_examples_by_node.values())),
            "val_count": int(len(val_ds)),
            "val_data_mode": "real" if getattr(val_ds, "real_mode", False) else "synthetic",
            "val_accuracy": float(metrics["accuracy"]),
            "val_macro_f1": float(metrics["macro_f1"]),
            "val_loss": float(metrics["loss"]),
            "fit_duration_s": float(fit_info.get("fit_duration_s", 0.0)),
            "round_duration_s": float(round_duration_s),
            "bytes_down_per_node": bytes_down_per_node,
            "bytes_down_total": bytes_down_per_node * len(responding_nodes),
            "bytes_up_by_node": bytes_up_by_node,
            "bytes_up_total": int(sum(bytes_up_by_node.values())),
            "wire_down_per_node": int(down_info.get("wire_down_per_node", 0)),
            "wire_up_by_node": fit_info.get("wire_up_by_node", {}),
            "model_hash": compute_model_hash(weights_dict),
        }
        append_jsonl(server_log, record)
        print(
            f"[Server] Vòng {server_round}/{num_rounds} ({record['algorithm']}): "
            f"val_acc={record['val_accuracy']:.4f}, val_f1={record['val_macro_f1']:.4f}, "
            f"nodes={responding_nodes}, up={record['bytes_up_total']} B, down={record['bytes_down_total']} B",
            flush=True,
        )
        return float(metrics["loss"]), {"accuracy": float(metrics["accuracy"]), "macro_f1": float(metrics["macro_f1"])}

    def on_fit_config_fn(server_round: int) -> dict[str, Any]:
        return {
            "round": int(server_round),
            "local_epochs": int(local_epochs),
            "seed": int(seed),
            "proximal_mu": float(proximal_mu),
        }

    strategy = _LoggedDeployFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=0,
        min_available_clients=min_available_clients,
        initial_parameters=initial_params,
        on_fit_config_fn=on_fit_config_fn,
        evaluate_fn=evaluate_fn,
    )
    strategy_holder["strategy"] = strategy
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=num_rounds))


app = ServerApp(server_fn=server_fn)
