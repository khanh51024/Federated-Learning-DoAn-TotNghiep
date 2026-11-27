"""Do do tre suy luan CPU cua SCAFFOLD fp32 (trace + freeze) va ban int8 theo giao thuc E5.

Giao thuc E5:
- Mo hinh fp32 duoc nap tu goi hien hanh, trace + freeze (torch.jit.trace + torch.jit.freeze).
- Mo hinh int8 duoc nap tu tep TorchScript int8 dong da kiem SHA-256 trong goi.
- Dau vao: torch.randn(1, 3, 224, 224) voi torch.manual_seed(0), khong tinh tien xu ly anh.
- 20 luot warmup, 200 luot do bang time.perf_counter_ns(), chay rieng cho 1 va 4 luong.
- Bao cao median, p90, p95, min, max (ms) cung CPU va quantized engine.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.demo_evidence import STORE, _published_model, load_evidence, select_quantized_engine


def _cpu_description() -> str:
    """Tra ve ten CPU chung chung (khong kem ten may/hostname)."""
    system = platform.system()
    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    elif system == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    return str(name).strip()
        except OSError:
            pass
    return (platform.processor() or platform.machine() or "unknown CPU").strip()


def _freeze_fp32(model: torch.nn.Module, seed: int) -> torch.jit.ScriptModule:
    model.eval()
    torch.manual_seed(seed)
    example = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        traced = torch.jit.trace(model, example)
        return torch.jit.freeze(traced.eval())


def _measure_runs(
    model: Any,
    x: torch.Tensor,
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    import time

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        samples_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            _ = model(x)
            t1 = time.perf_counter_ns()
            samples_ms.append((t1 - t0) / 1_000_000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "n": int(runs),
        "median_ms": float(np.percentile(arr, 50)),
        "mean_ms": float(np.mean(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def run_benchmark(
    fp32_id: str = "scaffold",
    int8_id: str = "scaffold_int8",
    threads: tuple[int, ...] = (1, 4),
    warmup: int = 20,
    runs: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    evidence = load_evidence(STORE)
    if not evidence.get("available"):
        raise RuntimeError(f"Goi mo hinh khong kha dung: {evidence.get('reason')}")

    engine = select_quantized_engine()
    supported_engines = list(torch.backends.quantized.supported_engines)
    fp32_info, fp32_raw = _published_model(evidence, fp32_id, STORE)
    int8_info, int8_model = _published_model(evidence, int8_id, STORE)
    fp32_frozen = _freeze_fp32(fp32_raw, seed=seed)

    results_fp32: list[dict[str, Any]] = []
    results_int8: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for n_threads in threads:
        torch.set_num_threads(n_threads)
        torch.manual_seed(seed)
        x = torch.randn(1, 3, 224, 224)

        m_fp32 = {"threads": int(n_threads), "actual_threads": int(torch.get_num_threads()), **_measure_runs(fp32_frozen, x, warmup, runs)}
        m_int8 = {"threads": int(n_threads), "actual_threads": int(torch.get_num_threads()), **_measure_runs(int8_model, x, warmup, runs)}
        results_fp32.append(m_fp32)
        results_int8.append(m_int8)

        diff = m_int8["median_ms"] - m_fp32["median_ms"]
        jitter = max(m_fp32["p90_ms"] - m_fp32["median_ms"], m_int8["p90_ms"] - m_int8["median_ms"])
        comparisons.append({
            "threads": int(n_threads),
            "int8_minus_fp32_median_ms": float(diff),
            "max_p90_minus_median_ms": float(jitter),
            "equivalent_within_jitter": bool(abs(diff) <= jitter),
            "assessment": "tuong duong" if abs(diff) <= jitter else ("int8 nhanh hon" if diff < 0 else "fp32 nhanh hon"),
        })

    return {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_id": evidence.get("bundle_id"),
        "fp32_model": {
            "model_id": fp32_id,
            "checkpoint_sha256": fp32_info.get("checkpoint_sha256"),
            "prepared": "torch.jit.trace + torch.jit.freeze",
        },
        "int8_model": {
            "model_id": int8_id,
            "checkpoint_sha256": int8_info.get("checkpoint_sha256"),
            "quantization": int8_info.get("quantization"),
            "prepared": "frozen dynamic Linear int8 TorchScript from active bundle",
        },
        "environment": {
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_model": _cpu_description(),
            "cpu_count_logical": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "quant_engine": engine,
            "supported_quant_engines": supported_engines,
        },
        "protocol": {
            "name": "E5",
            "batch": 1,
            "input": f"1x3x224x224 randn(seed={seed}), preprocessing excluded",
            "warmup": int(warmup),
            "timed": int(runs),
            "threads": [int(t) for t in threads],
            "seed": int(seed),
        },
        "latency_ms_torchscript": {
            "fp32": results_fp32,
            "int8": results_int8,
        },
        "comparison": comparisons,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU latency (E5) for SCAFFOLD fp32 vs int8.")
    parser.add_argument("--fp32-id", default="scaffold")
    parser.add_argument("--int8-id", default="scaffold_int8")
    parser.add_argument("--threads", default="1,4", help="Comma-separated thread counts, e.g. 1,4")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="Optional JSON output file path")
    args = parser.parse_args()

    threads = tuple(int(part.strip()) for part in args.threads.split(",") if part.strip())
    report = run_benchmark(
        fp32_id=args.fp32_id,
        int8_id=args.int8_id,
        threads=threads,
        warmup=args.warmup,
        runs=args.runs,
        seed=args.seed,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
