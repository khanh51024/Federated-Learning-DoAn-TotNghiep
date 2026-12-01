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
