"""scripts/build_submission.py: bố cục nộp bài đủ 4 thư mục, không lọt thứ không được phép, CSDL rỗng khớp lược đồ."""
from __future__ import annotations

import sqlite3

import pytest

from scripts import build_submission as bs


@pytest.fixture(scope="module")
def plan():
    return bs.build_plan("CropFed")


def test_plan_has_the_four_top_level_folders(plan):
    items, _missing = plan
    tops = {"/".join(i.target.split("/")[:2]) if i.target.startswith("CropFed/") else i.target.split("/")[0] for i in items}
    assert tops == {"CropFed/SETUP", "CropFed/SOURCE", "CropFed/DATABASE", "THESIS"}


def test_plan_never_ships_venv_runs_pycache_or_runtime_output(plan):
    items, _missing = plan
    banned = (".venv", "runs/", "__pycache__", ".pyc", "artifacts/web_runs", "artifacts/network_live", "artifacts/community_fl/state",
              "checkpoints/smoke", "source_cache.json")
    leaked = [i.target for i in items if any(b in i.target for b in banned)]
    assert leaked == []


def test_plan_targets_are_unique_and_relative(plan):
    items, _missing = plan
    targets = [i.target for i in items]
    assert len(targets) == len(set(targets))
    assert all(not t.startswith("/") and ".." not in t.split("/") for t in targets)


def test_plan_carries_the_active_model_bundle(plan):
    items, _missing = plan
    targets = {i.target for i in items}
    assert "CropFed/SETUP/artifacts/active_bundle.json" in targets
    assert any(t.startswith("CropFed/SETUP/artifacts/model_bundles/pc_v3_s42/") for t in targets)
    assert "CropFed/SOURCE/web/app.py" in targets and "CropFed/SOURCE/requirements.txt" in targets


def test_plan_carries_the_pc_training_package(plan):
    """Gói kết quả huấn luyện của nhóm PC phải có trong THESIS: mã nguồn, cấu hình, bảng kết quả, biểu đồ."""
    items, _missing = plan
    targets = {i.target for i in items}
    assert "THESIS/pc_v3_ket_qua/code/CODE_MANIFEST.json" in targets
    assert "THESIS/pc_v3_ket_qua/configs/partition_spec_v4.json" in targets
    assert "THESIS/pc_v3_ket_qua/results/KET_QUA_TONG_HOP_PC.md" in targets
    assert "THESIS/pc_v3_ket_qua/results/figures/F1_macroF1_theo_alpha.png" in targets
    assert "THESIS/pc_v3_ket_qua/kiem_lai_web/KIEM_LAI_VALIDATION.json" in targets
    # Ba thuật toán chịu non-IID chưa có trên web: phải kèm checkpoint.
    for role in ("fedprox", "moon", "scaffold_bn"):
        assert f"THESIS/pc_v3_ket_qua/models/{role}/checkpoint_best.pt" in targets


def test_plan_does_not_ship_checkpoints_already_in_the_setup_bundle(plan):
    """13 checkpoint đã nằm trong SETUP/artifacts/model_bundles/pc_v3_s42: không chép lại vào THESIS (trùng ~100 MB)."""
    items, _missing = plan
    shipped = {i.target for i in items}
    for role in ("centralized_adamw", "centralized_sgd", "fedavg", "scaffold", "local", "int8_dynamic_linear"):
        assert f"THESIS/pc_v3_ket_qua/models/{role}/checkpoint_best.pt" not in shipped
        assert not any(t.startswith(f"THESIS/pc_v3_ket_qua/models/{role}/") and t.endswith(".pt") for t in shipped)


def test_schema_and_empty_database_match_the_store(tmp_path):
    sql = bs.schema_sql()
    for table in ("meta", "heads", "rounds", "codes", "participants", "updates", "events"):
        assert f"CREATE TABLE {table}(" in sql, table
    db = tmp_path / "community.sqlite3"
    bs.write_empty_database(db)
    conn = sqlite3.connect(db)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rows = sum(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables)
    finally:
        conn.close()
    assert {"meta", "heads", "rounds", "codes", "participants", "updates", "events"} <= tables
    assert rows == 0


def test_dry_run_writes_nothing_and_refuses_output_inside_repo(tmp_path, capsys):
    out = tmp_path / "nop"
    assert bs.main(["--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert bs.main(["--out", str(bs.ROOT / "tmp" / "nop_trong_repo")]) == 2
