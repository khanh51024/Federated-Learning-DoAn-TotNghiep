"""Dựng bộ dữ liệu MINI bằng ẢNH THẬT để chạy Flower trình diễn trên máy cá nhân trong vài phút (không phải kết quả khoa học).

Từ một phân vùng PlantVillage đã có (mặc định `label01` = lệch nhãn nặng, α = 0,1), lấy tối đa N ảnh mỗi nhóm bệnh MÀ TỪNG CLIENT ĐANG CÓ,
nên độ lệch nhãn giữa các client được giữ nguyên (client nào thiếu nhóm nào thì vẫn thiếu nhóm đó). Mỗi client có thư mục ảnh RIÊNG
(`images_client_XX/`) để thấy tận mắt rằng ảnh của client này không nằm ở nơi khác; máy chủ chỉ có thư mục ảnh đánh giá (`images_eval/`).

Đầu ra (chỉ ghi trong tmp/, đã gitignore; script xóa thư mục --out cũ trước khi dựng lại):
    <out>/partition/partition_config.json, clients/client_XX.csv, global_val.csv
    <out>/images_client_00 …/                    ảnh học của từng client (chỉ từ split train, bản sao đúng byte)
    <out>/images_eval/                           ảnh đánh giá của máy chủ (CHỈ từ split val, bỏ test)
    <out>/mini_manifest.json                     số ảnh, mã băm từng tệp danh sách

Chạy:
    python scripts/make_mini_partition.py                       # ~6 ảnh mỗi nhóm mỗi client, 3 ảnh val mỗi nhóm
    python scripts/make_mini_partition.py --clients 0,1         # chỉ dựng 2 client 00 và 01
Rồi chạy Flower trên bộ này bằng flower_deploy/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = 5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pick_per_class(rows: list[dict[str, str]], per_class: int, rng: random.Random) -> list[dict[str, str]]:
    """Tối đa `per_class` ảnh mỗi nhãn, chọn ngẫu nhiên có hạt giống; thứ tự đầu ra ổn định theo (nhãn, đường dẫn)."""
    by_label: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)
    chosen: list[dict[str, str]] = []
    for label in sorted(by_label):
        group = sorted(by_label[label], key=lambda r: r["relative_path"])
        chosen.extend(rng.sample(group, min(per_class, len(group))))
    return sorted(chosen, key=lambda r: (int(r["label"]), r["relative_path"]))


def copy_images(rows: list[dict[str, str]], source_root: Path, target_root: Path) -> None:
    for row in rows:
        source = source_root / row["relative_path"]
        if not source.is_file():
            raise SystemExit(f"thiếu ảnh {source}")
        target = target_root / row["relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def build(
    source: Path,
    dataset_root: Path,
    out: Path,
    per_class: int,
    val_per_class: int,
    seed: int,
    clients: tuple[int, ...] = tuple(range(CLIENTS)),
) -> dict:
    config = json.loads((source / "partition_config.json").read_text(encoding="utf-8"))
    rng = random.Random(seed)
    if out.exists():
        shutil.rmtree(out)
    partition = out / "partition"
    n_k: dict[int, int] = {}
    classes_per_client: dict[int, int] = {}
    train_paths: set[str] = set()
    for client in clients:
        fields, rows = read_csv(source / "clients" / f"client_{client:02d}.csv")
        picked = pick_per_class(rows, per_class, rng)
        write_csv(partition / "clients" / f"client_{client:02d}.csv", fields, picked)
        copy_images(picked, dataset_root, out / f"images_client_{client:02d}")
        train_paths.update(r["relative_path"] for r in picked)
        n_k[client] = len(picked)
        classes_per_client[client] = len({r["label"] for r in picked})

    fields, val_source_rows = read_csv(source / "global_val.csv")
    val_picked = pick_per_class(val_source_rows, val_per_class, rng)
    write_csv(partition / "global_val.csv", fields, val_picked)
    copy_images(val_picked, dataset_root, out / "images_eval")

    val_paths = {r["relative_path"] for r in val_picked}
    overlap = train_paths & val_paths
    if overlap:
        raise SystemExit(f"ảnh train và val trùng nhau: {sorted(overlap)[:3]}")

    mini = dict(config)
    mini.update({
        "n_k": [n_k.get(c, 0) for c in range(CLIENTS)],
        "protocol": "flower_mini_demo_v1",
        "note": "Bộ mini để trình diễn Flower bằng ảnh thật (chỉ lấy train + val từ " + source.name + ", bỏ test); KHÔNG phải kết quả khoa học.",
        "mini_source_partition": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "mini_per_class": per_class,
        "mini_val_per_class": val_per_class,
        "mini_clients": list(clients),
        "mini_seed": seed,
    })
    mini.pop("partition_metrics", None)
    mini.pop("split_diagnostics", None)
    (partition / "partition_config.json").write_text(json.dumps(mini, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    manifest = {
        "source": mini["mini_source_partition"],
        "seed": seed,
        "per_class": per_class,
        "val_per_class": val_per_class,
        "clients": list(clients),
        "images_per_client": {str(c): n_k[c] for c in clients},
        "classes_per_client": {str(c): classes_per_client[c] for c in clients},
        "val_images": len(val_picked),
        "files_sha256": {str(p.relative_to(partition)).replace("\\", "/"): sha256_file(p) for p in sorted(partition.rglob("*")) if p.is_file()},
    }
    (out / "mini_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="data/partitions_stage2_scratch_v3/label01", help="phân vùng nguồn (có partition_config.json, clients/, global_val.csv)")
    parser.add_argument("--dataset-root", default="data/dataset_sources/PlantVillage-Dataset/raw/color", help="thư mục gốc ảnh PlantVillage")
    parser.add_argument("--out", default="tmp/flower_mini")
    parser.add_argument("--per-class", type=int, default=6, help="ảnh tối đa mỗi nhóm bệnh mỗi client (từ train)")
    parser.add_argument("--val-per-class", type=int, default=3, help="ảnh tối đa mỗi nhóm bệnh để đánh giá (từ val)")
    parser.add_argument("--clients", default="0,1,2,3,4", help="danh sách client_id cần tạo (vd: 0,1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = (ROOT / args.out).resolve()
    allowed = (ROOT / "tmp").resolve()
    if allowed not in out.parents:
        print(f"[mini] --out phải nằm trong {allowed} (script xóa thư mục này trước khi dựng lại)", file=sys.stderr)
        return 1
    source = (ROOT / args.source).resolve()
    dataset_root = (ROOT / args.dataset_root).resolve()
    for need in (source / "partition_config.json", source / "global_val.csv", dataset_root):
        if not need.exists():
            print(f"[mini] thiếu {need}", file=sys.stderr)
            return 1
    clients = tuple(int(c.strip()) for c in args.clients.split(",") if c.strip())
    manifest = build(source, dataset_root, out, args.per_class, args.val_per_class, args.seed, clients=clients)
    total = sum(manifest["images_per_client"].values())
    print(f"[mini] đã dựng {out}")
    for c in clients:
        n = manifest["images_per_client"][str(c)]
        classes = manifest["classes_per_client"][str(c)]
        print(f"  client {c:02d}: {n:>4d} ảnh train, {classes}/38 nhóm bệnh (thư mục images_client_{c:02d})")
    print(f"  tổng ảnh học {total}; máy chủ giữ {manifest['val_images']} ảnh val trong images_eval (không dùng test)")
    print(Counter(manifest["classes_per_client"].values()) and "  độ lệch nhãn được giữ: mỗi client chỉ có một phần số nhóm bệnh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
