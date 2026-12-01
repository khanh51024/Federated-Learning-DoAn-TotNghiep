"""Nhập số kiểm thử cuối (P6) do NHÓM HUẤN LUYỆN công bố, để tab 4.2 của web hiện được dữ liệu mà không mở lại tập kiểm thử.

Gói PC v3 chỉ được đồ án đánh giá trên tập kiểm định; tập kiểm thử và tập ngoài chỉ được mở một lần, ở bước P6 của nhóm huấn luyện.
Script này KHÔNG chạy mô hình và KHÔNG đọc ảnh: nó chỉ đọc lại `results/p6/P6_RESULT.json` của gói kết quả, giữ nguyên số trung bình và độ lệch
chuẩn giữa các hạt giống, rồi ghi bản gọn kèm SHA-256 của tệp nguồn. Chỉ giữ các nhóm có từ 3 hạt giống trở lên (nhóm mô tả 1 hạt giống và
nhóm chẩn đoán R-DIAG bị bỏ, đúng như `KET_QUA_TONG_HOP_PC.md`).

Chạy: python scripts/import_p6_report.py   ->  artifacts/p6_final_test.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import bundle, registry as reg  # noqa: E402

DEFAULT_SOURCE = "docs/pc_v3_ket_qua/results/p6/P6_RESULT.json"
SCHEMA_VERSION = 1
MIN_SEEDS = 3
SET_ORDER = ("PD172", "PD463", "PVL", "EXT")
SETS = [
    {"id": "PD172", "label": "PlantDoc legacy (PD-172)", "legacy": True},
    {"id": "PD463", "label": "PlantDoc legacy (PD-463)", "legacy": True},
    {"id": "PVL", "label": "PlantVillage legacy", "legacy": True},
    {"id": "EXT", "label": "Ngoài hiện trường (EXT-FINAL, 440 ảnh, 7 nhóm)", "legacy": False},
]
FL_METHODS = {
    "fedavg": "FedAvg", "scaffold": "SCAFFOLD", "fedprox": "FedProx", "fedbn": "FedBN", "moon": "MOON",
    "scaffold_bn": "SCAFFOLD-BN", "fedavg_fp16_uplink": "FedAvg, gửi trọng số float16",
}
PHASE_D = {"qs": "lệch số lượng (qs)", "ss": "lệch đặc trưng (ss)"}
# Thứ tự trình bày: hai mức trần, FedAvg theo α, rồi các thuật toán chịu non-IID theo α
METHOD_ORDER = ("central|adamw", "central|sgd", "fl|fedavg", "fl_phase_d|fedavg", "fl|fedavg_fp16_uplink", "fl|scaffold", "fl|fedprox",
                "fl|fedbn", "fl|moon", "fl|scaffold_bn")


class P6Error(ValueError):
    pass


def _alpha_text(alpha: float) -> str:
    return "α = " + (str(int(alpha)) if float(alpha).is_integer() else str(alpha).replace(".", ","))


def _describe(group_id: str) -> dict[str, Any] | None:
    """Tên người đọc được cho id nhóm của P6 (`họ|phương pháp|α hoặc kịch bản`); None cho nhóm không đưa lên web."""
    family, method, third = (group_id.split("|") + ["", "", ""])[:3]
    if family == "central" and method in ("adamw", "sgd"):
        return {"key": f"central|{method}", "method": f"Centralized ({'AdamW' if method == 'adamw' else 'SGD'})", "condition": "gom ảnh về một máy", "alpha": None}
    if family == "fl" and method in FL_METHODS:
        alpha = float(third)
        return {"key": f"fl|{method}", "method": FL_METHODS[method], "condition": _alpha_text(alpha), "alpha": alpha}
    if family == "fl_phase_d" and method == "fedavg" and third in PHASE_D:
        return {"key": "fl_phase_d|fedavg", "method": "FedAvg", "condition": PHASE_D[third], "alpha": None, "order": list(PHASE_D).index(third)}
    return None


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise P6Error(f"giá trị không phải số hữu hạn: {value!r}")
    return float(value)


def build_report(raw: bytes, source_path: str, bundle_id: str) -> dict[str, Any]:
    data = json.loads(raw)
    analysis = data["analysis"]
    groups = []
    for group_id, group in analysis["groups_mean_sd"].items():
        meta = _describe(group_id)
        if meta is None:
            continue
        seeds = len(group["members"])
        if seeds < MIN_SEEDS:
            continue
        cells = {}
        for set_id in SET_ORDER:
            accuracy = group["sets"][set_id]["accuracy"]
            if accuracy["n"] != seeds:
                raise P6Error(f"{group_id}/{set_id}: số hạt giống {accuracy['n']} khác số thành viên {seeds}")
            cells[set_id] = {"mean": round(_finite(accuracy["mean"]), 6), "sd": round(_finite(accuracy["sd"]), 6)}
        groups.append({"id": group_id, **meta, "seeds": seeds, "accuracy": cells})
    if not groups:
        raise P6Error("không có nhóm nào đủ 3 hạt giống trong tệp P6")
    rank = {key: i for i, key in enumerate(METHOD_ORDER)}
    groups.sort(key=lambda g: (rank[g["key"]], g["alpha"] if g["alpha"] is not None else 0, g.get("order", 0)))
    for g in groups:
        g.pop("key"), g.pop("order", None)
    holm = [{
        "test": row["test"], "images": int(row["n"]), "accuracy_a": round(_finite(row["acc_r3data_pc"]), 6),
        "accuracy_b": round(_finite(row["acc_other"]), 6), "platform_b": row["platform_other"], "p": round(_finite(row["p"]), 6),
        "p_holm": round(_finite(row["p_holm"]), 6), "reject": bool(row["reject"]),
    } for row in analysis["deploy_family_holm4"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "source": {"path": source_path, "sha256": hashlib.sha256(raw).hexdigest(), "stage": data["stage"], "eval_raw_sha256": data["eval_raw_sha256"]},
        "sets": SETS,
        "groups": groups,
        "deploy_holm": holm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="P6_RESULT.json của gói kết quả (tương đối so với gốc repo)")
    args = parser.parse_args()
    source = Path(args.source)
    source = source if source.is_absolute() else ROOT / source
    manifest = bundle.load_manifest()
    if not manifest.get("bundle_id"):
        print("Chưa có gói mô hình đang dùng (import_manifest.json).", file=sys.stderr)
        return 1
    report = build_report(source.read_bytes(), args.source.replace("\\", "/"), manifest["bundle_id"])
    out = reg.abs_path(reg.P6_FINAL_TEST_JSON)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[p6] đã ghi {reg.P6_FINAL_TEST_JSON}: {len(report['groups'])} nhóm, {len(report['deploy_holm'])} phép so Holm, gói {report['bundle_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
