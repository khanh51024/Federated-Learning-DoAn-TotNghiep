"""Số kiểm thử cuối (P6) của NHÓM HUẤN LUYỆN cho tab 4.2 (/api/evidence/final-test).

Đồ án không chạy mô hình PC v3 trên các tập này (quy tắc "test mở một lần"); web chỉ trích lại báo cáo do `scripts/import_p6_report.py` ghi từ
`results/p6/P6_RESULT.json` của gói kết quả. Fail-closed: thiếu tệp, sai phiên bản hay thuộc gói khác thì giữ lại kèm lý do, không hiện số.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict

from src import bundle, registry as reg

SCHEMA_VERSION = 1
SET_IDS = ("PD172", "PD463", "PVL", "EXT")


def _withheld(reason: str) -> Dict[str, Any]:
    return {"available": False, "reason": reason}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _problem(report: Dict[str, Any]) -> str | None:
    if report.get("schema_version") != SCHEMA_VERSION:
        return "báo cáo kiểm thử cuối có phiên bản không đọc được"
    expected = bundle.load_manifest().get("bundle_id")
    if not expected or report.get("bundle_id") != expected:
        return "báo cáo kiểm thử cuối thuộc gói mô hình khác với gói đang phục vụ"
    groups = report.get("groups")
    if not isinstance(groups, list) or not groups:
        return "báo cáo kiểm thử cuối không có nhóm nào"
    for group in groups:
        cells = group.get("accuracy") or {}
        if not isinstance(group.get("seeds"), int) or group["seeds"] < 3:
            return "báo cáo kiểm thử cuối có nhóm dưới 3 hạt giống"
        if not all(_is_number((cells.get(s) or {}).get("mean")) and _is_number((cells.get(s) or {}).get("sd")) for s in SET_IDS):
            return "báo cáo kiểm thử cuối có ô thiếu số"
    for row in report.get("deploy_holm") or []:
        if not all(_is_number(row.get(key)) for key in ("accuracy_a", "accuracy_b", "p", "p_holm", "images")):
            return "báo cáo kiểm thử cuối có phép so Holm thiếu số"
    return None


def build() -> Dict[str, Any]:
    try:
        report = json.loads(reg.abs_path(reg.P6_FINAL_TEST_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _withheld("Chưa có số kiểm thử cuối của nhóm huấn luyện cho gói này (chạy scripts/import_p6_report.py).")
    if not isinstance(report, dict):
        return _withheld("Báo cáo kiểm thử cuối không đọc được.")
    problem = _problem(report)
    if problem:
        return _withheld(problem[0].upper() + problem[1:] + ".")
    return {"available": True, **report}
