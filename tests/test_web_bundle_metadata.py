"""Kiểm thử siêu dữ liệu gói mô hình (overall validation, alpha, seed, format) qua API và demo_evidence."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from web.app import app
from web.demo_evidence import load_evidence, predict_published


def test_load_evidence_exposes_alpha_seed_and_overall_validation():
    evidence = load_evidence()
    assert evidence["available"] is True
    assert evidence["seed"] == 42
    assert evidence["partition_scheme"] == "label_alpha_0_1"
    assert evidence["alpha"] == pytest.approx(0.1)

    by_id = {m["model_id"]: m for m in evidence["models"]}
    scaffold = by_id["scaffold"]
    scaffold_int8 = by_id["scaffold_int8"]
    assert "format" not in scaffold
    assert scaffold_int8["format"] == "torchscript_int8"

    for model_id, expected_acc, expected_f1, expected_pd_f1 in (
        ("scaffold", 0.920659, 0.901321, 0.483368),
        ("scaffold_int8", 0.921960, 0.903493, 0.484391),
    ):
        metrics = by_id[model_id]["metrics"]
        assert metrics["overall"]["count"] == 4613
        assert metrics["overall"]["top1_accuracy"] == pytest.approx(expected_acc, abs=1e-4)
        assert metrics["overall"]["macro_f1_supported"] == pytest.approx(expected_f1, abs=1e-4)
        assert metrics["plantdoc"]["macro_f1_supported"] == pytest.approx(expected_pd_f1, abs=1e-4)


def test_predict_published_and_models_api_expose_overall_alpha_seed_format():
    img = Image.new("RGB", (64, 64), (70, 120, 50))
    fp32 = predict_published(img, "scaffold")
    int8 = predict_published(img, "scaffold_int8")

    assert fp32["alpha"] == pytest.approx(0.1)
    assert fp32["seed"] == 42
    assert "model_format" not in fp32
    assert fp32["model_validation"]["overall"]["count"] == 4613

    assert int8["alpha"] == pytest.approx(0.1)
    assert int8["seed"] == 42
    assert int8["model_format"] == "torchscript_int8"
    assert int8["model_validation"]["overall"]["count"] == 4613
    assert "int8 động, chỉ lớp Linear (classifier); các lớp conv vẫn fp32" in int8["quantization"]["note"]

    resp = TestClient(app).get("/api/models")
    assert resp.status_code == 200
    payload = resp.json()
    by_key = {m["inference_key"]: m for m in payload["models"] if m.get("inference_key")}
    assert by_key["scaffold"]["alpha"] == pytest.approx(0.1)
    assert by_key["scaffold"]["seed"] == 42
    assert by_key["scaffold"]["format"] == "state_dict"
    assert by_key["scaffold"]["metrics_summary"]["overall_count"] == 4613
    assert by_key["scaffold_int8"]["format"] == "torchscript_int8"
    assert by_key["scaffold_int8"]["metrics_summary"]["overall_count"] == 4613
