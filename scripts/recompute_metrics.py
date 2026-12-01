"""Tính lại số liệu của web từ ảnh, nhãn và logit gốc, để người xem tự kiểm. CHỈ ĐỌC: không ghi vào artifacts/.

Không dùng code báo cáo của dự án (report_*.py, evidence_service.py). Chỉ dùng: danh sách ảnh (manifest của release), logit đã lưu
của lần chấm trên CPU (data/reeval/*.npz) và công thức viết lại ở đây bằng numpy. Hai việc cần chạy mô hình (--verify-images,
--image) tải đúng checkpoint của gói đang dùng, nên mới chứng minh logit đã lưu là của ảnh thật chứ không phải số bịa.

Các mục (mặc định chạy hết trừ các mục cần chọn riêng):
  table         số ảnh đúng / tổng, Top-1, Macro-F1, đúng loại cây của 7 mô hình theo từng nguồn ảnh (tập kiểm tra và tập giữ riêng)
  mcnemar       Centralized so với FedAvg trên PlantDoc: McNemar chính xác và khoảng tin cậy bootstrap theo cảnh
  calibration   nhiệt độ T (học trên tập hiệu chuẩn riêng) và ECE trước/sau
  fairness      mỗi client: nhóm bệnh có / không có ảnh học, độ chính xác Local-only và FedAvg; hệ số gộp n_k / n
  seeds         3 hạt giống từ artifacts/train_v4_results.json (số của máy GPU, bf16): trung bình và độ lệch chuẩn mẫu
  hashes        SHA-256 của 7 checkpoint so với giá trị gói công bố
Tùy chọn:
  --csv FILE.csv        mỗi ảnh một dòng (nhãn thật, dự đoán của 7 mô hình), mở bằng Excel để đếm tay; FILE phải nằm trong tmp/
  --verify-images N     lấy N ảnh ngẫu nhiên mỗi (tập, nguồn), chạy lại mô hình, so với logit đã lưu
  --image ẢNH.jpg       một ảnh qua 7 mô hình (giống trang Chẩn đoán ảnh)
  --compare-live URL    đối chiếu từng số với /api/evidence/summary của web (URL, hoặc đường dẫn tệp JSON đã tải về)

Chạy:
    python scripts/recompute_metrics.py
    python scripts/recompute_metrics.py --section table mcnemar
    python scripts/recompute_metrics.py --verify-images 6
    python scripts/recompute_metrics.py --compare-live https://datn.tranngochung.id.vn
Thoát mã 0 khi mọi phép đối chiếu khớp, 1 khi có số lệch, 2 khi thiếu dữ liệu để chạy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import registry as reg  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODELS = ("centralized", "fedavg", "local_00", "local_01", "local_02", "local_03", "local_04")
GROUPS = ("plantvillage", "field_other", "plantdoc")
GROUP_LABEL = {"plantvillage": "PlantVillage", "field_other": "Ngoài đồng, bộ khác", "plantdoc": "PlantDoc"}
SPLITS = {"val": ("val", "val.jsonl", "logits.npz", "val_{}"), "test": ("legacy_diagnostic_test", "legacy_diagnostic_test.jsonl", "holdout_logits.npz", "test_{}")}
SECTIONS = ("table", "mcnemar", "calibration", "fairness", "seeds", "hashes")
BOOTSTRAP = 2000
BINS = 15


class MissingData(RuntimeError):
    pass


# --------------------------------------------------------------------------- công thức (numpy thuần)
def source_group(source_dataset: str) -> str:
    return "plantvillage" if source_dataset == "PlantVillage" else "plantdoc" if source_dataset == "PlantDoc" else "field_other"


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """F1 trung bình trên các nhóm có ảnh thật trong tập (cách web gọi là "tính trên các nhóm có ảnh kiểm tra")."""
    scores = []
    for c in sorted(set(y.tolist())):
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(temperature)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(prob: np.ndarray, y: np.ndarray, bins: int = BINS) -> float:
    """Expected Calibration Error, 15 khoảng đều, độ tin cậy = xác suất lớn nhất."""
    conf, hit = prob.max(axis=1), prob.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            total += abs(float(hit[mask].mean()) - float(conf[mask].mean())) * float(mask.mean())
    return total


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar

    def nll(log_t: float) -> float:
        p = softmax(logits, float(np.exp(log_t)))
        return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded").x))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """p hai phía của McNemar chính xác (kiểm định nhị thức trên các cặp bất đồng)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n)


def cluster_bootstrap(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, resamples: int = BOOTSTRAP, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Khoảng 95% của top-1 từng bên và của hiệu a − b khi lấy mẫu lại THEO CỤM (ảnh cùng cảnh không độc lập)."""
    keys = sorted(set(clusters.tolist()))
    index = {k: np.where(clusters == k)[0] for k in keys}
    rng = np.random.default_rng(seed)
    acc_a, acc_b, diff = [], [], []
    for _ in range(resamples):
        pick = np.concatenate([index[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        acc_a.append(a[pick].mean())
        acc_b.append(b[pick].mean())
        diff.append(a[pick].mean() - b[pick].mean())
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731
    return {"a": q(acc_a), "b": q(acc_b), "diff": q(diff)}


# --------------------------------------------------------------------------- nạp dữ liệu
def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}".replace(".", ",") + "%"


def dec(x: float, digits: int = 3, sign: bool = False) -> str:
    return f"{x:{'+' if sign else ''}.{digits}f}".replace(".", ",")


def num(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def release_dir() -> Path:
    return reg.abs_path(reg.RELEASE_DIR)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise MissingData(f"thiếu {path}. Cần dữ liệu release (data/dataset_sources/, nhánh dataset-sources của GitHub).")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Split:
    """Một tập ảnh (kiểm tra hoặc giữ riêng): nhãn, nguồn, cảnh, và logit của 7 mô hình."""

    def __init__(self, key: str):
        manifest, rows_file, logits_file, pattern = SPLITS[key]
        self.key = key
        self.rows = read_rows(release_dir() / "manifests" / rows_file)
        self.y = np.array([int(r["class_id"]) for r in self.rows])
        self.group = np.array([source_group(r["source_dataset"]) for r in self.rows])
        self.scene = np.array([str(r.get("parent_scene_id")) for r in self.rows])
        path = ROOT / "data" / "reeval" / logits_file
        if not path.is_file():
            raise MissingData(f"thiếu {path}. Tạo bằng: python scripts/evaluate_published_models.py (vài chục phút trên CPU).")
        npz = np.load(path, allow_pickle=True)
        self.logits = {m: npz[pattern.format(m)] for m in MODELS}
        for m, arr in self.logits.items():
            if arr.shape != (len(self.rows), 38):
                raise MissingData(f"logit {m} của tập {key} có hình dạng {arr.shape}, không khớp {len(self.rows)} ảnh trong manifest.")
        self.pred = {m: a.argmax(axis=1) for m, a in self.logits.items()}


def classes() -> list[str]:
    taxonomy = json.loads((release_dir() / "taxonomy.json").read_text(encoding="utf-8"))
    items = taxonomy["classes"] if isinstance(taxonomy, dict) and "classes" in taxonomy else taxonomy
    return [c["name"] if isinstance(c, dict) else c for c in items]


def crop_of(names: list[str]) -> np.ndarray:
    return np.array([n.split("___")[0] for n in names])


def shard_counts() -> list[Counter]:
    """Số ảnh học của từng client cho từng nhóm bệnh (phân vùng web đang dùng)."""
    train = {r["sample_id"]: int(r["class_id"]) for r in read_rows(release_dir() / "manifests" / "train.jsonl")}
    folder = release_dir() / "partitions" / reg.PARTITION_SCHEME
    out = []
    for k in range(5):
        rows = read_rows(folder / f"client_{k:02d}.jsonl")
        out.append(Counter(train[r["sample_id"] if isinstance(r, dict) else r] for r in rows))
    return out


# --------------------------------------------------------------------------- các mục
def section_table(splits: dict[str, Split]) -> dict[str, Any]:
    names = classes()
    crop = crop_of(names)
    result: dict[str, Any] = {}
    for key, sp in splits.items():
        print(f"\n== BẢNG SỐ LIỆU · {'tập kiểm tra' if key == 'val' else 'tập giữ riêng'} ({num(len(sp.rows))} ảnh, logit CPU fp32)")
        counts = {g: int((sp.group == g).sum()) for g in GROUPS}
        print("   " + " · ".join(f"{GROUP_LABEL[g]} {num(counts[g])}" for g in GROUPS))
        head = f"{'Mô hình':12s} {'Chung':>8s}" + "".join(f" | {GROUP_LABEL[g][:12]:>12s} đúng/tổng · top1 · F1 · cây" for g in GROUPS)
        print(head)
        result[key] = {}
        for m in MODELS:
            pred = sp.pred[m]
            row: dict[str, Any] = {"overall": {"count": len(sp.y), "correct": int((pred == sp.y).sum()), "macro_f1": macro_f1(sp.y, pred),
                                               "crop": float((crop[pred] == crop[sp.y]).mean())}}
            cells = []
            for g in GROUPS:
                k = sp.group == g
                cell = {"count": int(k.sum()), "correct": int((pred[k] == sp.y[k]).sum()), "macro_f1": macro_f1(sp.y[k], pred[k]),
                        "crop": float((crop[pred[k]] == crop[sp.y[k]]).mean())}
                row[g] = cell
                cells.append(f"{cell['correct']:>5d}/{cell['count']:<5d} {pct(cell['correct'] / cell['count']):>7s} {dec(cell['macro_f1'], 4)} {pct(cell['crop'], 1):>6s}")
            result[key][m] = row
            print(f"{m:12s} {pct(row['overall']['correct'] / row['overall']['count']):>8s} | " + " | ".join(cells))
    return result


def section_mcnemar(splits: dict[str, Split]) -> None:
    print("\n== SO SÁNH CENTRALIZED VỚI FEDAVG TRÊN PLANTDOC (cùng ảnh, ghép cặp)")
    for key, sp in splits.items():
        k = sp.group == "plantdoc"
        a, b = sp.pred["centralized"][k] == sp.y[k], sp.pred["fedavg"][k] == sp.y[k]
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        ci = cluster_bootstrap(a.astype(float), b.astype(float), sp.scene[k])
        n_scene = len(set(sp.scene[k].tolist()))
        print(f"  {'tập kiểm tra' if key == 'val' else 'tập giữ riêng'}: {int(k.sum())} ảnh PlantDoc từ {n_scene} cảnh")
        print(f"    Centralized {int(a.sum())}/{int(k.sum())} = {pct(a.mean())} [{pct(ci['a'][0], 1)}; {pct(ci['a'][1], 1)}]   FedAvg {int(b.sum())}/{int(k.sum())} = {pct(b.mean())} [{pct(ci['b'][0], 1)}; {pct(ci['b'][1], 1)}]")
        print(f"    hiệu {dec(100 * (a.mean() - b.mean()), 2, True)} điểm [{dec(100 * ci['diff'][0], 1, True)}; {dec(100 * ci['diff'][1], 1, True)}] · chỉ Centralized đúng {only_a} ảnh, chỉ FedAvg đúng {only_b} ảnh · McNemar chính xác p = {mcnemar_exact(only_a, only_b):.3g}")
    print("  (khoảng tin cậy bootstrap dùng số ngẫu nhiên riêng nên lệch web khoảng 0,1 đến 0,4 điểm là bình thường)")


def section_calibration(val: Split) -> dict[str, Any]:
    print("\n== NHIỆT ĐỘ T VÀ ECE (T học trên tập hiệu chuẩn riêng, KHÔNG học trên tập kiểm tra)")
    cal_rows = read_rows(release_dir() / "manifests" / "calibration.jsonl")
    y_cal = np.array([int(r["class_id"]) for r in cal_rows])
    npz = np.load(ROOT / "data" / "reeval" / "logits.npz", allow_pickle=True)
    out: dict[str, Any] = {}
    print(f"{'Mô hình':12s} {'T':>7s} | " + " | ".join(f"ECE {GROUP_LABEL[g][:14]:>14s} thô → chỉnh T" for g in GROUPS))
    for m in MODELS:
        cal = npz[f"cal_{m}"]
        if cal.shape[0] != len(y_cal):
            raise MissingData(f"logit hiệu chuẩn của {m} không khớp {len(y_cal)} ảnh trong calibration.jsonl")
        t = fit_temperature(cal, y_cal)
        cells, entry = [], {"T": t}
        for g in GROUPS:
            k = val.group == g
            raw, scaled = ece(softmax(val.logits[m][k]), val.y[k]), ece(softmax(val.logits[m][k], t), val.y[k])
            entry[g] = {"raw": raw, "scaled": scaled}
            cells.append(f"{dec(raw)} → {dec(scaled)}".rjust(32))
        out[m] = entry
        print(f"{m:12s} {dec(t, 4):>7s} | " + " | ".join(cells))
    return out


def section_fairness(splits: dict[str, Split]) -> dict[str, Any]:
    shards = shard_counts()
    n_k = [sum(c.values()) for c in shards]
    total = sum(n_k)
    print("\n== MỖI CLIENT: ẢNH HỌC VÀ HỆ SỐ GỘP FEDAVG (w = Σ n_k/n · w_k)")
    for k, (counts, n) in enumerate(zip(shards, n_k)):
        print(f"  client {k:02d}: n_k = {num(n):>6s} ảnh · n_k/n = {dec(n / total, 4)} · {len(counts)}/38 nhóm có ảnh")
    concentrated = sum(1 for c in range(38) if (tot := sum(s[c] for s in shards)) and max(s[c] for s in shards) / tot >= 0.9)
    print(f"  {concentrated}/38 nhóm có từ 90% ảnh học nằm ở một client")
    out: dict[str, Any] = {}
    for key, sp in splits.items():
        print(f"\n  -- {'tập kiểm tra' if key == 'val' else 'tập giữ riêng'}: Local-only của client k / FedAvg, tách theo việc client k có ảnh học nhóm đó hay không")
        out[key] = {}
        for k, counts in enumerate(shards):
            has = np.array([counts[int(c)] > 0 for c in sp.y])
            cells = {}
            for label, mask in (("có ảnh", has), ("thiếu ảnh", ~has)):
                cells[label] = {"n": int(mask.sum()), "local": float((sp.pred[f"local_{k:02d}"][mask] == sp.y[mask]).mean()),
                                "fedavg": float((sp.pred["fedavg"][mask] == sp.y[mask]).mean())}
            out[key][f"client_{k:02d}"] = cells
            print(f"    client {k:02d}: nhóm có ảnh (n={num(cells['có ảnh']['n'])}) Local {pct(cells['có ảnh']['local'], 1)} · FedAvg {pct(cells['có ảnh']['fedavg'], 1)}"
                  f"   |   nhóm thiếu ảnh (n={num(cells['thiếu ảnh']['n'])}) Local {pct(cells['thiếu ảnh']['local'], 1)} · FedAvg {pct(cells['thiếu ảnh']['fedavg'], 1)}")
    return out


def section_seeds() -> dict[str, Any]:
    path = ROOT / "artifacts" / "train_v4_results.json"
    if not path.is_file():
        raise MissingData(f"thiếu {path}")
    runs = json.loads(path.read_text(encoding="utf-8"))["runs"]
    metrics = ("plantvillage_test", "field_same_source_test", "plantdoc_holdout_v3", "plantwild_strict")
    seeds = sorted({r["seed"] for r in runs.values()})
    print(f"\n== 3 HẠT GIỐNG {seeds} (số do máy GPU RTX 3090 tính, bf16; khác logit CPU ở các mục trên nên đếm ảnh có thể lệch vài ảnh)")
    print(f"{'Cách':12s} {'Chỉ số':24s} " + " ".join(f"{'s' + str(s):>8s}" for s in seeds) + f" {'TB':>8s} {'độ lệch chuẩn mẫu':>18s}")
    out: dict[str, Any] = {}
    for method in ("centralized", "fedavg", "local"):
        for metric in metrics:
            by_seed = []
            for s in seeds:
                vals = [r[metric]["top1"] for r in runs.values() if r["method"] == method and r["seed"] == s]
                by_seed.append(float(np.mean(vals)))   # Local-only: trung bình 5 client trong một hạt giống
            arr = np.array(by_seed)
            out.setdefault(method, {})[metric] = {"by_seed": dict(zip(map(str, seeds), by_seed)), "mean": float(arr.mean()), "std": float(arr.std(ddof=1))}
            print(f"{method:12s} {metric:24s} " + " ".join(f"{pct(v):>8s}" for v in by_seed) + f" {pct(arr.mean()):>8s} {dec(100 * arr.std(ddof=1), 2):>14s} điểm")
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def section_hashes() -> bool:
    print("\n== SHA-256 CỦA 7 CHECKPOINT (so với giá trị gói công bố và hiện ở Phụ lục B của web)")
    from web.demo_evidence import load_evidence

    evidence = load_evidence()
    if not evidence.get("available"):
        raise MissingData("gói mô hình chưa qua cổng kiểm: " + str(evidence.get("reason")))
    bundle_dir = reg.abs_path(reg.DEMO_BUNDLE_DIR)
    manifest = json.loads((bundle_dir / "import_manifest.json").read_text(encoding="utf-8"))
    files = {m["model_id"]: bundle_dir / m["dir"] / m["file"] for m in manifest["models"]}
    ok = True
    for model in evidence["models"]:
        actual = sha256_file(files[model["model_id"]])
        match = actual == model["checkpoint_sha256"]
        ok &= match
        print(f"  {'✓' if match else '✗ LỆCH'} {model['model_id']:12s} {actual}")
    print("  Tự kiểm bằng PowerShell:  Get-FileHash artifacts\\model_bundles\\v4b_s42\\fedavg\\checkpoint_best.pt -Algorithm SHA256")
    return ok


# --------------------------------------------------------------------------- tùy chọn
def write_csv(path_text: str, splits: dict[str, Split]) -> None:
    out = Path(path_text).resolve()
    tmp = (ROOT / "tmp").resolve()
    if tmp not in out.parents:
        raise SystemExit(f"--csv phải nằm trong {tmp} (thư mục tạm đã gitignore), không ghi rải vào repo")
    out.parent.mkdir(parents=True, exist_ok=True)
    names = classes()
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tap", "sample_id", "anh", "nguon", "nhan_that"] + [f"{m}_doan" for m in MODELS] + [f"{m}_dung" for m in MODELS])
        for key, sp in splits.items():
            for i, row in enumerate(sp.rows):
                writer.writerow([key, row["sample_id"], row["relative_path"], GROUP_LABEL[sp.group[i]], names[sp.y[i]]]
                                + [names[sp.pred[m][i]] for m in MODELS] + [int(sp.pred[m][i] == sp.y[i]) for m in MODELS])
    print(f"\nĐã ghi {out} (mỗi ảnh một dòng; trong Excel: lọc cột 'nguon' rồi cộng cột '<mô hình>_dung' để đếm số ảnh đúng)")


def load_models(only: tuple[str, ...]):
    from scripts import evaluate_published_models as ep

    bundle_dir = reg.abs_path(reg.DEMO_BUNDLE_DIR)
    manifest = json.loads((bundle_dir / "import_manifest.json").read_text(encoding="utf-8"))
    paths = {m["model_id"]: bundle_dir / m["dir"] / m["file"] for m in manifest["models"]}
    return ep, {m: ep._load_model(paths[m]) for m in only}, bundle_dir


def verify_images(per_group: int, splits: dict[str, Split]) -> bool:
    import random

    import torch

    torch.set_num_threads(4)
    ep, models, bundle_dir = load_models(MODELS)
    transform = ep._load_contract_transforms(bundle_dir)
    root = reg.abs_path(reg.DATASET_SOURCES_DIR)
    rng = random.Random(20261102)
    print(f"\n== CHẠY LẠI MÔ HÌNH TRÊN ẢNH THẬT: {per_group} ảnh ngẫu nhiên mỗi (tập, nguồn), cả 7 mô hình, so với logit đã lưu")
    worst, bad, total = 0.0, 0, 0
    for key, sp in splits.items():
        for g in GROUPS:
            idx = [i for i in range(len(sp.rows)) if sp.group[i] == g]
            pick = rng.sample(idx, min(per_group, len(idx)))
            sub = [sp.rows[i] for i in pick]
            dataset = ep.ManifestImages(sub, root, transform)
            batch = torch.stack([dataset[j][0] for j in range(len(sub))])
            bytes_ok = sum(1 for r in sub if (p := root / r["relative_path"]).is_file() and sha256_file(p) == r["byte_sha256"])
            line = []
            with torch.inference_mode():
                for m, model in models.items():
                    out = model(batch).numpy()
                    ref = sp.logits[m][pick]
                    diff = float(np.abs(out - ref).max())
                    worst = max(worst, diff)
                    same = int((out.argmax(1) == ref.argmax(1)).sum())
                    bad += len(pick) - same
                    total += len(pick)
                    line.append(f"{m[:5]}{m[-2:] if m.startswith('local') else ''}:{same}/{len(pick)}")
            print(f"  {key:4s} {GROUP_LABEL[g]:20s} byte ảnh khớp manifest {bytes_ok}/{len(sub)} · cùng dự đoán với bản lưu: " + " ".join(line))
    print(f"  lệch logit lớn nhất {worst:.2e}; {total - bad}/{total} dự đoán trùng với số đã lưu")
    return bad == 0 and worst < 1e-3


def predict_image(path_text: str) -> None:
    import torch
    from PIL import Image  # noqa: F401  (đảm bảo Pillow có sẵn trước khi nạp)

    path = Path(path_text).resolve()
    if not path.is_file():
        raise SystemExit(f"không thấy ảnh {path}")
    ep, models, bundle_dir = load_models(MODELS)
    transform = ep._load_contract_transforms(bundle_dir)
    batch = torch.stack([ep.ManifestImages([{"relative_path": path.name}], path.parent, transform)[0][0]])
    names = classes()
    print(f"\n== MỘT ẢNH QUA 7 MÔ HÌNH: {path.name}  (xác suất thô; trang Chẩn đoán ảnh hiện cả số đã hiệu chuẩn T)")
    with torch.inference_mode():
        for m, model in models.items():
            prob = softmax(model(batch).numpy())[0]
            top = np.argsort(prob)[::-1][:3]
            print(f"  {m:12s} " + " · ".join(f"{names[i]} {pct(prob[i], 1)}" for i in top))


def compare_live(source: str, splits: dict[str, Split], calib: dict[str, Any] | None) -> bool:
    print(f"\n== ĐỐI CHIẾU VỚI WEB: {source}")
    if source.startswith("http"):
        url = source.rstrip("/") + ("" if source.rstrip("/").endswith("/api/evidence/summary") else "/api/evidence/summary")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "recompute-metrics"}), timeout=60) as response:
            live = json.loads(response.read().decode("utf-8"))
    else:
        live = json.loads(Path(source).read_text(encoding="utf-8"))
    names = classes()
    crop = crop_of(names)
    checked, mismatches = 0, []

    def compare(label: str, mine: Any, theirs: Any, digits: int | None = None) -> None:
        nonlocal checked
        checked += 1
        good = theirs is not None and (round(float(mine), digits) == round(float(theirs), digits) if digits is not None else int(mine) == int(theirs))
        if not good:
            mismatches.append((label, mine, theirs))

    for key, section in (("val", live.get("reeval") or {}), ("test", live.get("holdout") or {})):
        if not section.get("available"):
            print(f"  web không có phần {key}: {section.get('reason')}")
            continue
        sp = splits[key]
        for entry in section["models"]:
            m = entry["model_id"]
            for g in GROUPS:
                k = sp.group == g
                cell = entry[g]
                p = sp.pred[m][k]
                compare(f"{key}/{m}/{g} số ảnh", k.sum(), cell["count"])
                compare(f"{key}/{m}/{g} số ảnh đúng", (p == sp.y[k]).sum(), cell["correct"])
                compare(f"{key}/{m}/{g} Macro-F1", macro_f1(sp.y[k], p), cell["macro_f1"], 4)
                compare(f"{key}/{m}/{g} đúng loại cây", (crop[p] == crop[sp.y[k]]).mean(), cell["crop_accuracy"], 4)
            if key == "val" and "overall" in entry:
                compare(f"val/{m}/chung số ảnh đúng", (sp.pred[m] == sp.y).sum(), entry["overall"]["correct"])
            if key == "val" and calib and entry.get("temperature"):
                compare(f"val/{m}/T", calib[m]["T"], entry["temperature"], 3)
                for g in GROUPS:
                    cal = (entry.get("calibration") or {}).get(g) or {}
                    if "ece_raw" in cal:
                        compare(f"val/{m}/{g} ECE thô", calib[m][g]["raw"], cal["ece_raw"], 3)
                        compare(f"val/{m}/{g} ECE chỉnh T", calib[m][g]["scaled"], cal["ece_temperature_scaled"], 3)
    shards = shard_counts()
    n_k = [sum(c.values()) for c in shards]
    for row, n in zip((live.get("shards") or {}).get("clients") or [], n_k):
        if isinstance(row, dict) and "n_k" in row:
            compare(f"shard {row.get('client', '?')} số ảnh học", n, row["n_k"])
    fairness = (live.get("fairness") or {}).get("splits") or {}
    for key, sp in splits.items():
        for client, cells in ((fairness.get(key) or {}).get("by_client") or {}).items():
            k = int(client.split("_")[1])
            has = np.array([shards[k][int(c)] > 0 for c in sp.y])
            for name, mask in (("classes_with_images", has), ("classes_without_images", ~has)):
                compare(f"công bằng {key}/{client}/{name} n", mask.sum(), cells[name]["n"])
                compare(f"công bằng {key}/{client}/{name} Local", (sp.pred[f"local_{k:02d}"][mask] == sp.y[mask]).mean(), cells[name]["local"], 4)
                compare(f"công bằng {key}/{client}/{name} FedAvg", (sp.pred["fedavg"][mask] == sp.y[mask]).mean(), cells[name]["fedavg"], 4)
    release = live.get("leakage") or {}
    for name, split_key in (("train", "train.jsonl"), ("val", "val.jsonl"), ("calibration", "calibration.jsonl")):
        if (release.get("counts") or {}).get(name) is not None:
            compare(f"số ảnh release/{name}", len(read_rows(release_dir() / "manifests" / split_key)), release["counts"][name])
    print(f"  đã đối chiếu {checked} con số")
    if mismatches:
        print(f"  ✗ {len(mismatches)} số LỆCH:")
        for label, mine, theirs in mismatches[:40]:
            print(f"    {label}: tính lại = {mine!r} · web = {theirs!r}")
        return False
    print("  ✓ mọi số tính lại đều khớp web")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--section", nargs="+", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--csv", help="ghi từng ảnh một dòng; tệp phải nằm trong tmp/")
    parser.add_argument("--verify-images", type=int, metavar="N", default=0)
    parser.add_argument("--image", help="một ảnh qua 7 mô hình")
    parser.add_argument("--compare-live", metavar="URL_HOẶC_TỆP_JSON")
    args = parser.parse_args()
    ok = True
    try:
        needs_splits = bool(set(args.section) & {"table", "mcnemar", "calibration", "fairness"}) or args.csv or args.verify_images or args.compare_live
        splits = {k: Split(k) for k in SPLITS} if needs_splits else {}
        calibration = None
        if "table" in args.section:
            section_table(splits)
        if "mcnemar" in args.section:
            section_mcnemar(splits)
        if "calibration" in args.section or args.compare_live:
            calibration = section_calibration(splits["val"]) if "calibration" in args.section else None
        if "fairness" in args.section:
            section_fairness(splits)
        if "seeds" in args.section:
            section_seeds()
        if "hashes" in args.section:
            ok &= section_hashes()
        if args.csv:
            write_csv(args.csv, splits)
        if args.verify_images:
            ok &= verify_images(args.verify_images, splits)
        if args.image:
            predict_image(args.image)
        if args.compare_live:
            ok &= compare_live(args.compare_live, splits, calibration)
    except MissingData as exc:
        print(f"[recompute] {exc}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
