"""Kiem thu nhanh ServerApp/ClientApp (flower_deploy) va build_flower_deploy_package."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.app import Context, RecordDict
from flwr.cli.config_utils import load_and_validate
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from flower_deploy.client_app import client_fn
from flower_deploy.server_app import server_fn
from src.model.mobilenetv3 import create_model, get_parameters

ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "label", "class_name"])
        writer.writeheader()
        writer.writerows(rows)


def _mini_fixture(tmp_path: Path) -> Path:
    part = tmp_path / "partition"
    (part / "partition_config.json").parent.mkdir(parents=True, exist_ok=True)
    (part / "partition_config.json").write_text(json.dumps({"alpha": 0.1}), encoding="utf-8")
    for cid in (0, 1):
        rows = [
            {"relative_path": f"c{cid}/img_{i}.jpg", "label": str(i % 3), "class_name": f"Class_{i % 3}"}
            for i in range(6)
        ]
        _write_csv(part / "clients" / f"client_{cid:02d}.csv", rows)
    val_rows = [
        {"relative_path": f"val/img_{i}.jpg", "label": str(i % 3), "class_name": f"Class_{i % 3}"}
        for i in range(6)
    ]
    _write_csv(part / "global_val.csv", val_rows)
    return tmp_path


def test_flower_deploy_pyproject_is_valid():
    config, _warnings = load_and_validate(ROOT / "flower_deploy" / "pyproject.toml", check_module=True)
    assert config["tool"]["flwr"]["app"]["publisher"] == "cropfed"
    assert config["tool"]["flwr"]["app"]["components"]["serverapp"] == "server_app:app"
    assert config["tool"]["flwr"]["app"]["components"]["clientapp"] == "client_app:app"
    assert "proximal-mu" in config["tool"]["flwr"]["app"]["config"]


@pytest.mark.parametrize("proximal_mu,expected_algo", [(0.0, "fedavg"), (0.01, "fedprox")])
def test_flower_deploy_client_and_server_round_and_logs(tmp_path: Path, proximal_mu: float, expected_algo: str):
    data_root = _mini_fixture(tmp_path)
    part_dir = data_root / "partition"
    log_dir = tmp_path / "logs"

    init_model = create_model(num_classes=38, pretrained=False)
    init_weights = [v.cpu().numpy() for v in get_parameters(init_model).values()]
    expected_bytes = sum(arr.nbytes for arr in init_weights)
    assert expected_bytes == 6275944

    # ServerApp builds FedAvg strategy + server validation evaluate_fn
    s_ctx = Context(
        run_id=9001,
        node_id=1,
        node_config={},
        state=RecordDict(),
        run_config={
            "num-server-rounds": 1,
            "local-epochs": 1,
            "proximal-mu": proximal_mu,
            "min-fit-clients": 2,
            "min-available-clients": 2,
            "seed": 42,
            "eval-batch-size": 4,
            "pretrained-init": False,
            "require-real-data": False,
            "partition-dir": str(part_dir),
            "eval-dataset-root": str(data_root / "images_eval"),
            "log-dir": str(log_dir),
            "project-root": str(ROOT),
        },
    )
    server_components = server_fn(s_ctx)
    strategy = server_components.strategy
    fit_cfg = strategy.on_fit_config_fn(1)
    assert fit_cfg["proximal_mu"] == pytest.approx(proximal_mu)

    # Round 0 initial validation evaluation
    loss0, m0 = strategy.evaluate_fn(0, init_weights, {})
    assert np.isfinite(loss0) and 0.0 <= m0["accuracy"] <= 1.0

    # Two ClientApps run local training and write client JSONL logs
    client_outputs = []
    for cid, node_id in ((0, 1001), (1, 1002)):
        c_ctx = Context(
            run_id=9001,
            node_id=node_id,
            node_config={
                "client-id": cid,
                "partition-dir": str(part_dir),
                "dataset-root": str(data_root / f"images_client_{cid:02d}"),
                "seed": 42,
                "require-real-data": False,
                "log-dir": str(log_dir),
                "project-root": str(ROOT),
            },
            state=RecordDict(),
            run_config={"proximal-mu": proximal_mu, "batch-size": 3, "local-epochs": 1, "seed": 42},
        )
        client = client_fn(c_ctx).to_numpy_client() if hasattr(client_fn(c_ctx), "to_numpy_client") else None
        # ClientApp client_fn returns a Flower Client via NumPyClient.to_client(); extract wrapped fit via flwr.client.numpy_client
        from flwr.common import ConfigRecord, FitIns

        flwr_client = client_fn(c_ctx)
        res = flwr_client.fit(FitIns(parameters=ndarrays_to_parameters(init_weights), config=fit_cfg))
        client_outputs.append((str(node_id), res))

        client_log = log_dir / f"client_{cid:02d}_run_9001.jsonl"
        assert client_log.is_file()
        rec = json.loads(client_log.read_text(encoding="utf-8").splitlines()[-1])
        assert rec["node_id"] == node_id
        assert rec["client_id"] == cid
        assert rec["algorithm"] == expected_algo
        assert rec["num_examples"] == 6
        assert rec["bytes_downloaded"] == 6275944
        assert rec["bytes_uploaded"] == 6275944
        assert re.fullmatch(r"[0-9a-f]{8}", rec["machine_id"]), "log client phải có mã máy đã băm, không ghi tên máy"

    # Server round 1 configure_fit + aggregate_fit + evaluate_fn using _LoggedDeployFedAvg
    from flwr.server.client_proxy import ClientProxy

    class _DummyProxy(ClientProxy):
        def get_properties(self, ins, timeout, group_id): raise NotImplementedError
        def get_parameters(self, ins, timeout, group_id): raise NotImplementedError
        def fit(self, ins, timeout, group_id): raise NotImplementedError
        def evaluate(self, ins, timeout, group_id): raise NotImplementedError
        def reconnect(self, ins, timeout, group_id): raise NotImplementedError

    from flwr.common import FitRes, Status, Code

    strategy._round_start[1] = 0.0
    strategy._round_down[1] = {"bytes_down_per_node": 6275944, "wire_down_per_node": 6275944}
    pairs = [
        (
            _DummyProxy(cid),
            FitRes(
                status=Status(code=Code.OK, message="OK"),
                parameters=res.parameters,
                num_examples=res.num_examples,
                metrics=res.metrics,
            ),
        )
        for cid, res in client_outputs
    ]
    agg_params, _ = strategy.aggregate_fit(1, pairs, [])
    assert agg_params is not None
    agg_arrays = parameters_to_ndarrays(agg_params)
    loss1, m1 = strategy.evaluate_fn(1, agg_arrays, {})
    assert np.isfinite(loss1) and 0.0 <= m1["macro_f1"] <= 1.0

    server_lines = [
        json.loads(line)
        for line in (log_dir / "server_run_9001.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["round"] for r in server_lines] == [0, 1]
    r1 = server_lines[-1]
    assert r1["algorithm"] == expected_algo
    assert r1["init"] == "scratch"  # test truyền pretrained-init=False
    assert re.fullmatch(r"[0-9a-f]{8}", r1["server_machine_id"])
    assert r1["responding_node_ids"] == ["1001", "1002"]
    assert r1["num_examples_by_node"] == {"1001": 6, "1002": 6}
    assert r1["bytes_up_total"] == 2 * 6275944
    assert r1["bytes_down_total"] == 2 * 6275944
