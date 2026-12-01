"""Số kiểm thử cuối P6 của nhóm huấn luyện (tab 4.2): script nhập chỉ trích lại, dịch vụ fail-closed, báo cáo đã ghi khớp tệp nguồn."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts import import_p6_report as imp
from src import bundle, registry as reg
from web.app import app
from web.services import final_test_service as service

ROOT = Path(__file__).resolve().parents[1]


def _group(seeds: int, base: float) -> dict:
    cell = lambda mean: {"accuracy": {"mean": mean, "sd": 0.01, "n": seeds}}  # noqa: E731
    return {"members": [f"m{i}" for i in range(seeds)], "sets": {"PD172": cell(base), "PD463": cell(base + 0.01), "PVL": cell(0.99), "EXT": cell(0.12)}}


def _p6(**overrides) -> dict:
    data = {
        "stage": "P6 test", "eval_raw_sha256": "ab" * 32,
        "analysis": {
            "groups_mean_sd": {
                "fl|scaffold|0.1": _group(5, 0.48),
                "fl|fedavg|100.0": _group(3, 0.52),
                "central|adamw|None": _group(5, 0.55),
                "d4_descriptive|fedavg|0.1": _group(1, 0.43),          # một hạt giống: bị bỏ
                "rdiag_descriptive|fedbn|100.0": _group(3, 0.50),      # chẩn đoán: bị bỏ
                "fl|nhom_la|0.1": _group(5, 0.40),                     # phương pháp lạ: bị bỏ
            },
            "deploy_family_holm4": [{"test": "r3data_pc_vs_x", "n": 440, "acc_r3data_pc": 0.1, "acc_other": 0.15, "platform_other": "laptop", "p": 0.01, "p_holm": 0.04, "reject": True}],
        },
    }
    data.update(overrides)
    return data


def _build(data: dict) -> dict:
    return imp.build_report(json.dumps(data).encode("utf-8"), "x/P6_RESULT.json", "gói thử")


def test_only_groups_with_three_or_more_seeds_and_known_methods_reach_the_web_in_presentation_order():
    report = _build(_p6())
    assert [(g["method"], g["condition"], g["seeds"]) for g in report["groups"]] == [
        ("Centralized (AdamW)", "gom ảnh về một máy", 5), ("FedAvg", "α = 100", 3), ("SCAFFOLD", "α = 0,1", 5)]
    assert report["source"]["stage"] == "P6 test" and len(report["source"]["sha256"]) == 64
    assert report["deploy_holm"][0]["reject"] is True and report["deploy_holm"][0]["p_holm"] == 0.04


def test_numbers_are_copied_not_recomputed():
    report = _build(_p6())
    scaffold = next(g for g in report["groups"] if g["method"] == "SCAFFOLD")
    assert scaffold["accuracy"]["PD172"] == {"mean": 0.48, "sd": 0.01} and scaffold["accuracy"]["EXT"]["mean"] == 0.12


@pytest.mark.parametrize("mutate", [
    lambda d: d["analysis"]["groups_mean_sd"]["fl|scaffold|0.1"]["sets"]["EXT"]["accuracy"].update(mean=float("nan")),
    lambda d: d["analysis"]["groups_mean_sd"]["fl|scaffold|0.1"]["sets"]["EXT"]["accuracy"].update(n=2),
    lambda d: d["analysis"].update(groups_mean_sd={"d4_descriptive|fedavg|0.1": _group(1, 0.4)}),
])
def test_a_broken_p6_file_is_refused_instead_of_published(mutate):
    data = copy.deepcopy(_p6())
    mutate(data)
    with pytest.raises(imp.P6Error):
        _build(data)


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "p6_final_test.json"
    monkeypatch.setattr(service.reg, "abs_path", lambda rel: path if rel == reg.P6_FINAL_TEST_JSON else ROOT / rel)
    monkeypatch.setattr(service.bundle, "load_manifest", lambda *a, **k: {"bundle_id": "gói thử"})
    return path


def test_service_serves_a_matching_report(served: Path):
    served.write_text(json.dumps(_build(_p6())), encoding="utf-8")
    result = service.build()
    assert result["available"] is True and len(result["groups"]) == 3


def test_service_withholds_when_the_file_is_missing_or_belongs_to_another_bundle_or_has_a_hole(served: Path):
    assert service.build()["available"] is False
    report = _build(_p6())
    served.write_text(json.dumps({**report, "bundle_id": "gói khác"}), encoding="utf-8")
    assert "gói mô hình khác" in service.build()["reason"]
    broken = copy.deepcopy(report)
    broken["groups"][0]["accuracy"]["EXT"]["sd"] = None
    served.write_text(json.dumps(broken), encoding="utf-8")
    assert service.build()["available"] is False and "thiếu số" in service.build()["reason"]
    served.write_text(json.dumps({**report, "schema_version": 99}), encoding="utf-8")
    assert service.build()["available"] is False


def test_written_report_matches_the_team_file_it_was_imported_from():
    """Không ai sửa tay artifacts/p6_final_test.json: dựng lại từ P6_RESULT.json phải ra đúng nội dung đã ghi."""
    source = ROOT / imp.DEFAULT_SOURCE
    written = reg.abs_path(reg.P6_FINAL_TEST_JSON)
    if not source.is_file() or not written.is_file():
        pytest.skip("chưa có tệp nguồn P6 hoặc chưa chạy scripts/import_p6_report.py")
    manifest = bundle.load_manifest()
    rebuilt = imp.build_report(source.read_bytes(), imp.DEFAULT_SOURCE, manifest["bundle_id"])
    assert json.loads(written.read_text(encoding="utf-8")) == json.loads(json.dumps(rebuilt))
    assert all(math.isfinite(cell["mean"]) for g in rebuilt["groups"] for cell in g["accuracy"].values())


def test_http_route_returns_the_report_for_the_serving_bundle():
    if not reg.abs_path(reg.P6_FINAL_TEST_JSON).is_file():
        pytest.skip("chưa chạy scripts/import_p6_report.py")
    body = TestClient(app).get("/api/evidence/final-test").json()
    assert body["available"] is True and body["bundle_id"] == bundle.load_manifest()["bundle_id"]
    assert {s["id"] for s in body["sets"]} == {"PD172", "PD463", "PVL", "EXT"}
