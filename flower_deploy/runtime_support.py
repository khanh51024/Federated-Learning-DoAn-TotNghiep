"""Shared runtime path, sys.path, and JSONL logging helpers for flower_deploy."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def machine_id() -> str:
    """8 ký tự đầu SHA-256 của tên máy: phân biệt máy trong log mà không lộ tên máy (cùng cách với src/federated/client_app.py)."""
    import hashlib
    import socket

    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ndarrays_nbytes(arrays: list[np.ndarray]) -> int:
    return sum(int(np.asarray(arr).nbytes) for arr in arrays)


def _looks_like_repo_root(path: Path) -> bool:
    return (path / "src" / "model" / "mobilenetv3.py").is_file()


def ensure_project_root(context: Any = None) -> Path:
    """Resolve repository root cleanly even when SuperLink/SuperNode runs inside unpacked FAB dir."""
    candidates: list[Path] = []
    if context is not None:
        for cfg in (getattr(context, "node_config", None), getattr(context, "run_config", None)):
            if isinstance(cfg, dict) and cfg.get("project-root"):
                candidates.append(Path(str(cfg["project-root"])))
    env_root = os.environ.get("CROPFED_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    here = Path(__file__).resolve()
    candidates.extend([here.parent, *here.parents])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])

    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if _looks_like_repo_root(resolved):
            root_str = str(resolved)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            return resolved
    raise FileNotFoundError("Cannot locate repository root containing src/model/mobilenetv3.py; pass project-root or set CROPFED_ROOT")


def resolve_path(raw: str | Path, root: Path) -> Path:
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
