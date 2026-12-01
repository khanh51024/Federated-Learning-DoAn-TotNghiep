"""scripts/recompute_metrics.py: công thức đúng trên ví dụ nhỏ, và số tính lại độc lập khớp phần `reeval` / `holdout` của /api/evidence/summary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts import recompute_metrics as rm

ROOT = Path(__file__).resolve().parents[1]


def test_macro_f1_counts_only_classes_with_images():
    y = np.array([0, 0, 1, 1])
    assert rm.macro_f1(y, np.array([0, 0, 1, 1])) == 1.0
    # lớp 0: tp 1, fp 0, fn 1 -> 2/3; lớp 1: tp 2, fp 1, fn 0 -> 0,8; lớp 2 không có ảnh nên không tính
    assert rm.macro_f1(y, np.array([0, 1, 1, 1])) == pytest.approx((2 / 3 + 0.8) / 2)
    assert rm.macro_f1(y, np.array([2, 2, 2, 2])) == 0.0


def test_mcnemar_exact_matches_known_binomial_values():
    assert rm.mcnemar_exact(0, 0) == 1.0
    assert rm.mcnemar_exact(5, 5) == 1.0
    assert rm.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)   # 2 * C(10,0) / 2^10
    assert rm.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)


def test_ece_is_zero_for_perfect_calibration_and_large_for_overconfidence():
    prob = np.array([[1.0, 0.0]] * 4)
    assert rm.ece(prob, np.array([0, 0, 0, 0])) == 0.0
    assert rm.ece(prob, np.array([1, 1, 1, 1])) == pytest.approx(1.0)
    half = np.array([[0.9, 0.1]] * 10)
    assert rm.ece(half, np.array([0] * 5 + [1] * 5)) == pytest.approx(0.4)   # tự tin 90% nhưng đúng 50%


def test_temperature_above_one_for_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    logits = rng.normal(size=(600, 3)) * 4
    logits[np.arange(600), y] += 2.0           # thật sự có tín hiệu, nhưng logit quá lớn so với độ đúng
    wrong = rng.random(600) < 0.35
    logits[wrong, y[wrong]] -= 12.0
    assert rm.fit_temperature(logits, y) > 1.0
    assert rm.softmax(logits, 2.0).max(axis=1).mean() < rm.softmax(logits).max(axis=1).mean()


def test_cluster_bootstrap_resamples_whole_clusters():
    a = np.array([1.0, 1.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 1.0, 1.0])
    ci = rm.cluster_bootstrap(a, b, np.array(["x", "x", "y", "y"]), resamples=300, seed=1)
    # hai cụm đối xứng: mỗi lần lấy mẫu hiệu chỉ có thể là -1, 0 hoặc +1 (không bao giờ là giá trị lẻ giữa chừng)
    assert ci["diff"] == (-1.0, 1.0)


def test_source_group_maps_every_other_source_to_field_other():
    assert rm.source_group("PlantVillage") == "plantvillage"
    assert rm.source_group("PlantDoc") == "plantdoc"
    assert rm.source_group("mendeley_corn_leaf_disease") == "field_other"


def test_csv_output_must_stay_under_tmp(tmp_path):
    with pytest.raises(SystemExit):
        rm.write_csv(str(tmp_path / "x.csv"), {})


@pytest.fixture(scope="module")
def splits_and_evidence():
    from web.routers.inference import _gated_evidence

    evidence = _gated_evidence()
    if not evidence.get("available"):
        pytest.skip(f"bundle đối chứng chưa khả dụng: {evidence.get('reason')}")
    try:
        return {k: rm.Split(k) for k in rm.SPLITS}, evidence
    except rm.MissingData as exc:
        pytest.skip(str(exc))


def test_recomputed_numbers_match_the_evidence_summary(splits_and_evidence):
    """Hai đường tính độc lập (báo cáo của dự án và công thức viết lại ở đây) phải ra cùng một số."""
    from web.services import evidence_service

    splits, evidence = splits_and_evidence
    summary = evidence_service.summary(evidence)
    names = rm.classes()
    crop = rm.crop_of(names)
    compared = 0
    for key, section in (("val", summary["reeval"]), ("test", summary["holdout"])):
        if not section.get("available"):
            pytest.skip(f"phần {key} của summary chưa khả dụng")
        sp = splits[key]
        for entry in section["models"]:
            for group in rm.GROUPS:
                mask = sp.group == group
                pred = sp.pred[entry["model_id"]][mask]
                cell = entry[group]
                assert int(mask.sum()) == cell["count"]
                assert int((pred == sp.y[mask]).sum()) == cell["correct"], (key, entry["model_id"], group)
                assert round(rm.macro_f1(sp.y[mask], pred), 4) == cell["macro_f1"]
                assert round(float((crop[pred] == crop[sp.y[mask]]).mean()), 4) == cell["crop_accuracy"]
                compared += 1
    assert compared == 42


def test_compare_live_accepts_a_saved_summary_and_flags_a_changed_number(splits_and_evidence, tmp_path, capsys):
    import copy
    import json

    from web.services import evidence_service

    splits, evidence = splits_and_evidence
    summary = evidence_service.summary(evidence)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(summary), encoding="utf-8")
    assert rm.compare_live(str(good), splits, None) is True
    broken = copy.deepcopy(summary)
    broken["reeval"]["models"][1]["plantdoc"]["correct"] += 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(broken), encoding="utf-8")
    assert rm.compare_live(str(bad), splits, None) is False
    assert "plantdoc số ảnh đúng" in capsys.readouterr().out
