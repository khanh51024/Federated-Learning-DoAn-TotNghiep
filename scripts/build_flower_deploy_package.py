"""Dong goi ma flower_deploy va tap anh rieng cua client 01 thanh zip cho May 2."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_laptop2_entries(mini_dir: Path, client_id: int = 1) -> list[tuple[str, Path]]:
    entries: list[tuple[str, Path]] = []
    for rel_file in ("pyproject.toml", "requirements.txt", "CHAY_FLOWER_DOC_LAP_MAY2.bat"):
        src_file = ROOT / rel_file
        if src_file.is_file():
            entries.append((rel_file, src_file))

    for folder in ("flower_deploy", "src"):
        base = ROOT / folder
        for path in sorted(base.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            entries.append((path.relative_to(ROOT).as_posix(), path))

    part_cfg = mini_dir / "partition" / "partition_config.json"
    client_csv = mini_dir / "partition" / "clients" / f"client_{client_id:02d}.csv"
    img_dir = mini_dir / f"images_client_{client_id:02d}"
    for req in (part_cfg, client_csv, img_dir):
        if not req.exists():
            raise FileNotFoundError(f"Thieu du lieu client {client_id:02d}: {req}")

    entries.append(("tmp/flower_mini/partition/partition_config.json", part_cfg))
    entries.append((f"tmp/flower_mini/partition/clients/client_{client_id:02d}.csv", client_csv))
    for path in sorted(img_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(mini_dir).as_posix()
            entries.append((f"tmp/flower_mini/{rel}", path))
    return entries


def build_zip(mini_dir: Path, out_zip: Path, client_id: int = 1) -> dict:
    entries = collect_laptop2_entries(mini_dir, client_id=client_id)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, src in entries:
            zf.write(src, arcname)
    manifest = {
        "zip": str(out_zip.relative_to(ROOT)) if out_zip.is_relative_to(ROOT) else str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_file(out_zip),
        "client_id": client_id,
        "file_count": len(entries),
        "excludes": ["global_val.csv", "global_test.csv", "images_eval", "images_client_00"],
    }
    out_zip.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mini-dir", default="tmp/flower_mini")
    parser.add_argument("--out", default="tmp/flower_deploy_laptop2.zip")
    parser.add_argument("--client-id", type=int, default=1)
    args = parser.parse_args()

    manifest = build_zip((ROOT / args.mini_dir).resolve(), (ROOT / args.out).resolve(), client_id=args.client_id)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
