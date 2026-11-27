"""Dong goi ma flower_deploy, tap anh rieng cua client 01 va Python 3.11 + flwr 1.36.0 portable cho May 2."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PREFIXES = ("python/", "thu_vien/")
CLIENT_CLI_SPECS = (
    "flower-supernode = flwr.supernode.cli:flower_supernode",
    "flower-superexec = flwr.supercore.cli:flower_superexec",
    "flwr-clientapp = flwr.supernode.cli:flwr_clientapp",
)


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


def _build_portable_cli_shims(out_dir: Path) -> list[Path]:
    from pip._vendor.distlib.scripts import ScriptMaker

    maker = ScriptMaker(source_dir=None, target_dir=str(out_dir))
    maker.executable = "python.exe"
    maker.variants = {""}
    made: list[Path] = []
    for spec in CLIENT_CLI_SPECS:
        for created in maker.make(spec):
            made.append(Path(created))
    return made


def build_zip(
    mini_dir: Path,
    out_zip: Path,
    client_id: int = 1,
    runtime_zip: Path | None = None,
) -> dict:
    entries = collect_laptop2_entries(mini_dir, client_id=client_id)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".tmp")
    runtime_count = 0
    shim_names: list[str] = []

    with tempfile.TemporaryDirectory(prefix="flwr-shims-") as shim_tmp:
        shims = _build_portable_cli_shims(Path(shim_tmp)) if (runtime_zip and runtime_zip.is_file()) else []
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            if runtime_zip and runtime_zip.is_file():
                with zipfile.ZipFile(runtime_zip, "r") as rzf:
                    for info in rzf.infolist():
                        if info.filename.startswith(RUNTIME_PREFIXES) and not info.is_dir():
                            zf.writestr(info, rzf.read(info), compress_type=zipfile.ZIP_DEFLATED)
                            runtime_count += 1
                for shim_path in shims:
                    arcname = f"python/{shim_path.name}"
                    zf.write(shim_path, arcname)
                    shim_names.append(arcname)
                    runtime_count += 1
            for arcname, src in entries:
                zf.write(src, arcname)

    tmp_zip.replace(out_zip)
    manifest = {
        "zip": str(out_zip.relative_to(ROOT)) if out_zip.is_relative_to(ROOT) else str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": _sha256_file(out_zip),
        "client_id": client_id,
        "app_file_count": len(entries),
        "runtime_file_count": runtime_count,
        "file_count": len(entries) + runtime_count,
        "includes_portable_runtime": bool(runtime_count),
        "runtime_source": str(runtime_zip.relative_to(ROOT)) if (runtime_count and runtime_zip and runtime_zip.is_relative_to(ROOT)) else None,
        "portable_cli_shims": shim_names,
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
    parser.add_argument("--source-zip", default="tmp/LAPTOP_2_CHAY_NGAY.zip", help="goi co san python/ va thu_vien/")
    parser.add_argument("--code-only", action="store_true", help="chi dong goi ma + anh client, khong kem python/ va thu_vien/")
    args = parser.parse_args()

    runtime_zip = None if args.code_only else (ROOT / args.source_zip).resolve()
    manifest = build_zip(
        (ROOT / args.mini_dir).resolve(),
        (ROOT / args.out).resolve(),
        client_id=args.client_id,
        runtime_zip=runtime_zip,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
