"""Model Registry — nguồn sự thật DUY NHẤT cho mọi model/checkpoint/metric.

Nguyên tắc:
- File code KHÔNG tự hardcode đường dẫn checkpoint/metrics nữa; phải lấy hằng số tại đây.
- `artifacts/registry.json` do `scripts/build_registry.py` sinh ra; không bao giờ sửa tay.
- Đọc registry qua `load_registry()` / `get_model()` — fail-closed nếu registry chưa được sinh.

Xem hợp đồng đầy đủ trong docs/MODEL_REGISTRY.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src import bundle as _bundle

# Nhận dạng gói mô hình đang phục vụ web: đọc từ artifacts/active_bundle.json + import_manifest.json của gói (xem src/bundle.py).
# Thay mô hình = nhập gói mới rồi đổi con trỏ (scripts/swap_web_models.py), không sửa hằng số.
_BUNDLE_MANIFEST = _bundle.load_manifest()
WEB_REGISTRY_IDS = _bundle.registry_ids(_BUNDLE_MANIFEST)      # model_id (centralized, fedavg, local_00...) -> id trong registry.json
WEB_DISPLAY_NAMES = _bundle.display_names(_BUNDLE_MANIFEST)    # model_id -> "Centralized v4b"...


def web_id(model_id: str) -> str:
    """Id registry của mô hình web `model_id` của gói đang dùng."""
    return WEB_REGISTRY_IDS[model_id]



ROOT = Path(__file__).resolve().parents[1]

# schema_version của artifacts/registry.json (v2: pipeline/role/dataset/taxonomy + cổng web + danh mục .pt)
SCHEMA_VERSION = 2

# ---------------------------------------------------------------------------
# Thư mục chính
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = "artifacts"
CHECKPOINTS_DIR = "artifacts/checkpoints"
SMOKE_CHECKPOINTS_DIR = "artifacts/checkpoints/smoke"
METRICS_DIR = "artifacts/metrics"
DEMO_BUNDLE_DIR = _bundle.active_bundle_dir()   # artifacts/active_bundle.json; không có thì bundle.DEFAULT_DIR
WEB_RUNS_DIR = "artifacts/web_runs"
TRAINING_AUDIT_JSONL = f"{WEB_RUNS_DIR}/training_audit.jsonl"  # web/services/training_guard.py: ai bắt đầu/dừng huấn luyện
VERIFIED_DIR = "artifacts/verified"
VERIFIED_NETWORK_DIR = "artifacts/verified_network"
DATA_PREFLIGHT_JSON = "artifacts/data_preflight.json"
CLIENT_PREFLIGHT_DIR = "artifacts/client_preflight"
REPORT_EXPERIMENTS_DIR = "artifacts/report_experiments"

# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------
PARTITIONS_DIR = "data/partitions_stage2_scratch_v3"
SUITE_JSON = "data/partitions_stage2_scratch_v3/suite.json"
DATASET_MANIFEST_JSON = "data/dataset_manifest.json"

# ---------------------------------------------------------------------------
# Trạng thái / gates (tự sinh bởi script tương ứng)
# ---------------------------------------------------------------------------
REGISTRY_JSON = "artifacts/registry.json"
CANONICAL_MANIFEST_JSON = "artifacts/canonical_manifest.json"
PROVENANCE_VALIDATION_JSON = "artifacts/artifact_provenance_validation.json"
NETWORK_ARTIFACT_VALIDATION_JSON = "artifacts/network_artifact_validation.json"
PRE_DEMO_CHECK_JSON = "artifacts/pre_demo_check.json"
FINAL_ACCEPTANCE_JSON = "artifacts/final_acceptance.json"
STATUS_REPORT_JSON = "artifacts/status_report.json"
DOMAIN_GAP_REPORT_JSON = "artifacts/plantdoc_domain_gap_report.json"
PER_CLASS_REPORT_JSON = "artifacts/plantdoc_per_class_report.json"
CLIENT_SHARD_COUNTS_JSON = "artifacts/client_shard_class_counts.json"
LOCAL_REEVAL_JSON = "artifacts/local_reeval_report.json"  # scripts/evaluate_published_models.py
# Tập test giữ riêng của release (chưa từng dùng để chọn checkpoint): scripts/evaluate_published_models.py --holdout
HOLDOUT_SPLIT = "legacy_diagnostic_test"
# Ghim theo release_manifest.json (manifest_hashes.legacy_diagnostic_test) của release đã ghim RELEASE_SHA: máy chủ không có
# dataset vẫn kiểm được báo cáo test giữ riêng nói về đúng tập ảnh nào.
HOLDOUT_MANIFEST_SHA256 = _bundle.holdout(_BUNDLE_MANIFEST)["manifest_sha256"]
HOLDOUT_COUNTS = dict(_bundle.holdout(_BUNDLE_MANIFEST)["counts"])
HOLDOUT_EVAL_JSON = "artifacts/holdout_eval_report.json"
FULLFRAME_EVAL_JSON = "artifacts/fullframe_eval.json"  # scripts/eval_fullframe_plantdoc.py (ảnh nguyên khung vs ảnh cắt lá)
FULLFRAME_CROP_POLICY = "bbox_margin_8pct_v1"
INFERENCE_VARIANTS_JSON = "artifacts/inference_variants_eval.json"  # scripts/eval_inference_variants.py (TTA, giữ tỉ lệ, chọn loại cây, từ chối khi không chắc)
EXTERNAL_EVAL_SET_JSON = "artifacts/external_eval_set.json"  # scripts/build_external_eval_set.py (PlantWild, tập ảnh ngoài đồng đã loại ảnh trùng)
WEIGHT_EXCHANGE_AUDIT_JSON = "artifacts/weight_exchange_audit.json"  # scripts/audit_weight_exchange.py (đường truyền, làm tròn khi gộp, độ nhạy nén)
GD4_COMPRESSION_JSON = "artifacts/gd4_compression.json"  # scripts/eval_gd4_compression.py (GĐ4: nén trọng số khi truyền, lượng tử hóa int8 suy luận)
MODEL_WEIGHT_COMPARISON_JSON = "artifacts/model_weight_comparison.json"  # scripts/compare_model_weights.py (khoảng cách trọng số, CKA, nội suy Centralized-FedAvg)
AGGREGATION_EQUIVALENCE_JSON = "artifacts/aggregation_equivalence.json"  # scripts/aggregation_equivalence.py (FedSGD trùng GD tập trung, client drift)
EXTERNAL_EVAL_RESULTS_JSON = "artifacts/external_eval_results.json"  # scripts/eval_external_set.py (7 mô hình trên PlantWild đã loại ảnh trùng)
NETWORK_TAMPER_DIR = "artifacts/network_tamper_check"  # lần thử cố tình đổi trọng số trên mạng thật; để riêng, không thành lần đo mới nhất
NETWORK_LIVE_DIR = "artifacts/network_live"  # scripts/remote/run_network_server.sh: mỗi lần chạy một thư mục (progress.json, history.json); web và terminal cùng đọc (src/federated/run_view.py)
NETWORK_SPEEDTEST_DIR = "artifacts/network_speedtest"  # scripts/summarize_network_speedtest.py (đo tốc độ FedAvg giữa hai máy; KHÔNG phải độ chính xác)
FOUNDATION_MODEL_EVAL_JSON = "artifacts/foundation_model_eval.json"  # scripts/eval_foundation_models.py (BioCLIP, DINOv2: zero-shot và kNN, không huấn luyện)
DATA_GAP_REPORT_JSON = "artifacts/data_gap_report.json"  # scripts/report_data_gaps.py (ảnh ngoài đồng đã sẵn sàng theo lớp, trần Local-only)
RELEASE_V4_REPORT_JSON = "artifacts/release_v4_report.json"  # scripts/build_release_v4.py (đếm theo lớp/split/nguồn, loại trùng, audit rò rỉ, phân vùng)
DATASET_V4_VALUE_JSON = "artifacts/dataset_v4_value.json"  # scripts/eval_gallery_value.py (kNN DINOv2: thư viện v3 so với v4, không huấn luyện)
DATASET_V4_ABLATION_JSON = "artifacts/dataset_v4_value_ablation.json"  # scripts/ablate_gallery_value.py (thư viện v3 cộng từng nguồn mới, trên đặc trưng đã lưu)
RELEASE_V4_CONTRACT_JSON = "artifacts/release_v4_contract_check.json"  # scripts/verify_release_contract.py (các bộ kiểm của nhánh huấn luyện chạy trên release v4)
OOD_EVAL_SET_JSON = "artifacts/ood_eval_set.json"  # scripts/eval_ood_gate.py prepare (manifest ảnh không phải lá, khóa SHA-256)
OOD_GATE_EVAL_JSON = "artifacts/ood_gate_eval.json"  # scripts/eval_ood_gate.py evaluate (cổng từ chối ảnh không phải lá, không huấn luyện)
QUARANTINED_EVAL_JSON = "artifacts/quarantined_plantdoc_eval.json"  # scripts/eval_quarantined_plantdoc.py (lá PlantDoc bị cách ly, nhãn CHƯA kiểm)
LABEL_SCREENING_JSON = "artifacts/label_screening.json"  # scripts/record_label_screening.py (sàng lọc nhãn bằng mắt do AI làm, KHÔNG phải chuyên gia)
ERROR_GALLERY_DIR = "web/static/samples/errors"
ERROR_GALLERY_CATALOG_JSON = f"{ERROR_GALLERY_DIR}/catalog.json"  # scripts/build_error_gallery.py
TRAIN_V4_RESULTS_JSON = "artifacts/train_v4_results.json"  # scripts/eval_trained_v4.py (21 run: 3 hạt giống × Centralized, FedAvg, 5 Local-only; PlantWild đo ở máy này)
TRAINING_PROTOCOL_REPORT_JSON = "artifacts/training_protocol_report.json"  # scripts/report_training_protocol.py
STATISTICS_JSON = "artifacts/statistics_report.json"  # scripts/report_statistics.py (khoảng tin cậy theo cụm, McNemar)
P6_FINAL_TEST_JSON = "artifacts/p6_final_test.json"  # scripts/import_p6_report.py: số kiểm thử cuối P6 do NHÓM HUẤN LUYỆN chạy một lần; đồ án không chạy mô hình trên các tập này
PARTITION_SCHEMES_JSON = "artifacts/partition_schemes_class_counts.json"  # scripts/report_partition_schemes.py
RELEASE_LEAKAGE_AUDIT_JSON = "artifacts/release_leakage_audit.json"  # scripts/audit_release_leakage.py
# Dataset đã tải từ nhánh dataset-sources của GitHub (gitignored); chỉ máy có dataset mới sinh lại được báo cáo shard
DATASET_SOURCES_DIR = "data/dataset_sources"
RELEASE_V3_DIR = f"{DATASET_SOURCES_DIR}/mixed/pv_pd_v3"
RELEASE_DIR = _bundle.release_dir(_BUNDLE_MANIFEST)   # release mà gói đang dùng được đánh giá trên đó (v3 cho gói cũ, v4 cho gói v4b)
PARTITION_SCHEME = "label_alpha_0_1"  # scheme mà FedAvg v7 và 5 Local-only v7 dùng (bundle local/combined_summary.json)
# Ảnh mẫu có nhãn thật cho trang Chẩn đoán: nguồn (gitignored) và bản đã chép vào web (đi theo git, lên server)
DEMO_IMAGES_DIR = "data/demo_images"
DEMO_IMAGES_LABELS_CSV = f"{DEMO_IMAGES_DIR}/labels.csv"
DEMO_GALLERY_DIR = "web/static/samples/demo"
DEMO_GALLERY_CATALOG_JSON = f"{DEMO_GALLERY_DIR}/catalog.json"  # scripts/build_demo_gallery.py
TELEMETRY_HISTORY_JSON = "artifacts/metrics/telemetry_history.json"
NETWORK_FLOWER_HISTORY_JSON = "artifacts/metrics/network_flower_history.json"

# Học liên kết cộng đồng (mỗi người vào web là một client, chỉ học lớp cuối trên đặc trưng của backbone đóng băng).
# Thư mục gitignored: file ONNX/đặc trưng sinh bằng scripts/export_community_feature_model.py và
# scripts/build_community_eval_features.py; thư mục state/ chứa SQLite + các phiên bản head (bền qua khởi động lại).
COMMUNITY_FL_DIR = "artifacts/community_fl"
COMMUNITY_MANIFEST_JSON = f"{COMMUNITY_FL_DIR}/community_manifest.json"
COMMUNITY_FEATURE_MODEL_ONNX = f"{COMMUNITY_FL_DIR}/feature_model.onnx"
COMMUNITY_BASE_HEAD_NPZ = f"{COMMUNITY_FL_DIR}/base_head.npz"
COMMUNITY_EVAL_FEATURES_NPZ = f"{COMMUNITY_FL_DIR}/eval_features.npz"
COMMUNITY_STATE_DIR = f"{COMMUNITY_FL_DIR}/state"
COMMUNITY_DEMO_PACKS_DIR = "artifacts/community_demo_packs"  # scripts/build_community_demo_packs.py: gói ảnh nhỏ cho client demo trên trình duyệt
COMMUNITY_MODEL_ID = _bundle.community_model_id(_BUNDLE_MANIFEST)  # backbone đóng băng + head khởi điểm lấy từ model này (qua cổng web_visible)

# ---------------------------------------------------------------------------
# Canonical slots (chỉ được ghi bởi run khoa học thật, không bao giờ bởi smoke)
# ---------------------------------------------------------------------------
CENTRALIZED_BEST_PT = "artifacts/checkpoints/centralized_best.pt"
FEDAVG_BEST_PT = "artifacts/checkpoints/fedavg_best.pt"
FEDAVG_LAST_PT = "artifacts/checkpoints/fedavg_last.pt"
FEDERATED_NETWORK_GLOBAL_PT = "artifacts/checkpoints/federated_network_global.pt"
NETWORK_SMOKE_RUNS_DIR = "artifacts/web_runs/network_smoke"
ATTACK_MATRIX_OBSERVE_PT = "artifacts/checkpoints/attack_matrix_observe.pt"
ATTACK_MATRIX_REJECT_PT = "artifacts/checkpoints/attack_matrix_reject.pt"
NETWORK_RTT_CHECKPOINT_PT = "artifacts/checkpoints/network_rtt_checkpoint_test.pt"
PLANTVILLAGE_TRACED_PT = "artifacts/checkpoints/plantvillage_traced.pt"
# Ghim độc lập: trùng oid LFS ghi trong git (git lfs ls-files -l). Đổi file = phải sửa hằng số này có chủ đích.
PLANTVILLAGE_TRACED_SHA256 = "eab794cd9d9138f1e77d5dfc6166602da8a984b728c4228a23d7b84228cdf161"
DATASET_CLASSES_JSON = DATASET_MANIFEST_JSON  # nguồn thứ tự 38 lớp của model tham chiếu
SAMPLE_IMAGE = "artifacts/sample_test_leaf.jpg"  # ảnh dùng cho bài kiểm tra forward bắt buộc
INFERENCE_AUDIT_JSON = "artifacts/inference_audit.json"
LABELED_EVAL_JSON = "artifacts/labeled_inference_evaluation.json"
DEMO_RUNS_DIR = "artifacts/demo_runs"
DATA_PREFLIGHT_DEMO_GATE_JSON = "artifacts/data_preflight_demo_gate.json"

# Metrics chuẩn (họ scientific_canonical)
CENTRALIZED_RESULTS_JSON = "artifacts/metrics/centralized_results.json"
FEDAVG_RESULTS_JSON = "artifacts/metrics/fedavg_results.json"
LOCAL_ONLY_RESULTS_JSON = "artifacts/metrics/local_only_results.json"

# Run canonical Kaggle (metrics thật; checkpoint KHÔNG có trên máy này)
CANONICAL_RUN_ID = "20260910_162528__label_skew__s42_t42__71bbb9b0__029aba62"
CANONICAL_RUN_DIR = f"results/fedavg/{CANONICAL_RUN_ID}"
CANONICAL_TEST_METRICS_JSON = (
    f"results/fedavg/{CANONICAL_RUN_ID}/evaluations/b0cddc167068f46403c13595/test_metrics.json"
)
CANONICAL_RESOLVED_CONFIG = f"results/fedavg/{CANONICAL_RUN_ID}/resolved_config.yaml"

# Published demo bundle (hash-verified, pretrained mixed PV+PlantDoc)
DEMO_IMPORT_MANIFEST_JSON = f"{DEMO_BUNDLE_DIR}/import_manifest.json"
DEMO_PROTOCOL_ID = _bundle.protocol_id(_BUNDLE_MANIFEST)

# Thư mục quét .pt để chắc chắn mọi checkpoint trên đĩa đều có tên trong danh mục
# Chỉ loại ở gốc repo (không loại thư mục trùng tên nằm sâu trong artifacts/...)
CHECKPOINT_SCAN_EXCLUDE_ROOT = (".venv", ".git", ".tmp-agent", ".zcode", "tmp")
# Loại ở mọi độ sâu (tên hoặc tiền tố)
CHECKPOINT_SCAN_EXCLUDE_ANY = ("__pycache__", "pytest-of-", "torchinductor_")
REPORT_EXPERIMENTS_GLOB = "artifacts/report_experiments"
WEB_RUNS_GLOB = "artifacts/web_runs"
MODEL_BUNDLES_PREFIX = _bundle.BUNDLES_DIR      # gói mô hình dựng từ các run (scripts/import_run_bundle.py); gói không phải gói đang dùng là bản lưu để lùi
TRAIN_V4_RUNS_PREFIX = "runs/v4"           # đầu ra scripts/train_v4.py (runs/v4, runs/v4b...) kéo về từ máy GPU thuê, ngoài git
KAGGLE_RESULTS_DIR = "results/fedavg"
PC_PACKAGE_PREFIX = "docs/pc_v3_ket_qua"   # gói kết quả huấn luyện PC v3 do nhóm PC giao (mô hình + mã nguồn + bảng kết quả)

# ---------------------------------------------------------------------------
# Vai trò (role) — trả lời "model này dùng vào việc gì"
# ---------------------------------------------------------------------------
ROLE_CURRENT = "current"              # kết quả hiện hành (bundle đã kiểm hash)
ROLE_HISTORICAL = "historical"        # kết quả lịch sử, chỉ còn metrics
ROLE_TECHNICAL_DEMO = "technical_demo"  # smoke kỹ thuật (Flower/mạng), không khoa học
ROLE_REFERENCE = "reference"
ROLE_QUARANTINED = "quarantined"      # smoke bị cách ly

PIPELINE_EXTERNAL = "external_branch"  # train ngoài repo, import bundle
PIPELINE_LEGACY = "legacy_kaggle"      # pipeline Kaggle cũ (code ở legacy/)
PIPELINE_SRC = "src"                   # engine trong repo (Flower demo, simulation)

# Backend suy luận mà web/services/model_service.py biết cách gọi
BACKEND_PUBLISHED_BUNDLE = "published_bundle"        # web/demo_evidence.predict_published (kiểm hash bundle)
BACKEND_TORCHSCRIPT_REFERENCE = "torchscript_reference"  # web/plantvillage_reference.predict_plantvillage

KNOWN_PREPROCESSING = frozenset({"imagenet_eval_v1", "canonical_v1", "get_default_transform(eval)", "hf_half_256_224"})
COMMUNITY_SIMULATION_JSON = f"{COMMUNITY_FL_DIR}/simulation_report.json"  # thí nghiệm mô phỏng học phân tán cộng đồng
REPORT_SNAPSHOTS_DIR = "artifacts/report_snapshots"  # scripts/swap_web_models.py: bản chụp báo cáo của gói đang dùng, để lùi gói
CLIENT_FAIRNESS_JSON = "artifacts/client_fairness_report.json"  # scripts/report_client_fairness.py: độ chính xác trên lớp client có / không có ảnh học
SWEEP_V4_DIR = "artifacts/sweep_v4"  # scripts/eval_sweep_v4.py: bảng và biểu đồ theo cách chia client × thuật toán × hạt giống
DISTRIBUTED_VERIFICATION_DIR = "artifacts/distributed_verification"  # bằng chứng kiểm trọng số, GPU/Ray và run v4
FEDSGD_EQUIVALENCE_JSON = "artifacts/fedsgd_equivalence.json"  # kiểm GD toàn mô hình và ảnh thật, không mở tập niêm phong
SEALED_TEST_JSON = "artifacts/sealed_test_result.json"  # scripts/run_sealed_test.py: kết quả tập niêm phong, chỉ sinh một lần
WEB_MODEL_CHECK_JSON = "artifacts/web_model_check.json"  # scripts/web_model_check.py: dự đoán trên web so với tính toán offline
PLANTVILLAGE_EVAL_JSON = "artifacts/plantvillage_reference_eval.json"  # đánh giá lại mô hình PlantVillage (không huấn luyện lại)

# ---------------------------------------------------------------------------
# Family & status semantics (bảng tra cho build_registry + UI)
# ---------------------------------------------------------------------------
FAMILY_SCIENTIFIC_CANONICAL = "scientific_canonical"
FAMILY_PUBLISHED_DEMO = "published_demo"
FAMILY_NETWORK_DEMO = "network_demo"
FAMILY_REFERENCE = "reference"
FAMILY_SMOKE = "smoke"

FAMILY_DESCRIPTIONS = {
    FAMILY_SCIENTIFIC_CANONICAL: (
        "Kết quả khoa học canonical (scratch, PlantVillage thuần) từ run Kaggle "
        f"{CANONICAL_RUN_ID}. Chỉ số từ metrics JSON của run; KHÔNG so sánh với họ published_demo."
    ),
    FAMILY_PUBLISHED_DEMO: (
        "Checkpoint pretrained mixed PlantVillage+PlantDoc (protocol "
        f"{DEMO_PROTOCOL_ID}), hash-verified khi import. Dùng cho demo web/inference, "
        "KHÔNG phải kết quả khoa học của protocol GĐ2 scratch."
    ),
    FAMILY_NETWORK_DEMO: (
        "Checkpoint từ các bài test mạng Flower (RTT, attack matrix, smoke network). "
        "Chỉ dùng demo kỹ thuật, cấm dùng làm chỉ số khoa học."
    ),
    FAMILY_REFERENCE: "Model tham chiếu (TorchScript), không phải checkpoint FedAvg.",
    FAMILY_SMOKE: (
        "Checkpoint synthetic smoke (accuracy 1.0 / 0.0263 do dữ liệu dummy). "
        "CẤM dùng trong luận văn; đã cách ly vào artifacts/checkpoints/smoke/."
    ),
}


def abs_path(relative: str) -> Path:
    """Chuyển đường dẫn tương đối (POSIX) trong registry thành đường dẫn tuyệt đối."""
    return ROOT / relative


def load_registry() -> dict[str, Any]:
    """Đọc artifacts/registry.json. Fail-closed nếu chưa sinh."""
    path = abs_path(REGISTRY_JSON)
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có {REGISTRY_JSON}. Chạy: python scripts/build_registry.py "
            "(hoặc python scripts/update_status.py) để sinh registry."
        )
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{REGISTRY_JSON} có schema_version={registry.get('schema_version')!r} "
            "không tương thích — chạy lại scripts/build_registry.py."
        )
    return registry


def get_model(model_id: str) -> dict[str, Any]:
    """Lấy một entry model theo model_id. KeyError nếu không có."""
    registry = load_registry()
    for model in registry.get("models", []):
        if model.get("model_id") == model_id:
            return model
    known = [m.get("model_id") for m in registry.get("models", [])]
    raise KeyError(f"model_id={model_id!r} không có trong registry. Đang có: {known}")


def iter_models(family: str | None = None) -> list[dict[str, Any]]:
    """Danh sách model, lọc theo family nếu có."""
    registry = load_registry()
    models = registry.get("models", [])
    if family is None:
        return models
    return [m for m in models if m.get("family") == family]


def web_visible_models() -> list[dict[str, Any]]:
    """Các model được phép hiển thị trên web (đã qua đủ 5 điều kiện của cổng registry)."""
    return [m for m in iter_models() if m.get("web_visible") is True]


def code_fingerprint() -> str:
    """Dấu vân tay mã nguồn (src/web/scripts/tests) đọc thẳng từ đĩa, chuẩn hóa xuống dòng.

    Dùng để biết một kết quả gate (vd. final_acceptance) có còn đúng với mã hiện tại không,
    mà không phụ thuộc commit (commit đổi mỗi khi chính file trạng thái được commit)."""
    digest = hashlib.sha256()
    for top in ("src", "web", "scripts", "tests"):
        base = ROOT / top
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if (
                path.is_file()
                and path.suffix in {".py", ".js", ".html", ".css"}
                and "__pycache__" not in path.parts
            ):
                digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
                digest.update(b"\x00")
                digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def network_history_is_real(history: dict[str, Any]) -> bool:
    """Run Flower mạng dùng ảnh thật từ đầu đến cuối: ép client và bộ đánh giá dùng ảnh thật, mọi client trong audit dùng ảnh thật,
    có số đo trên tập test giữ riêng (cùng tiêu chí với cổng network_global_artifact của scripts/pre_demo_check.py)."""
    clients = [c for r in history.get("audit_rounds") or [] for c in (r.get("clients") or [])]
    test = history.get("final_test_metrics")
    return (bool(history.get("require_real_clients")) and bool(clients) and all(c.get("data_mode") == "real" for c in clients)
            and bool(history.get("require_real_evaluation")) and isinstance(test, dict)
            and all(k in test for k in ("accuracy", "loss", "macro_f1")))


def real_network_run() -> dict[str, Any] | None:
    """Lịch sử của run Flower mạng dùng ảnh thật, hoặc None. Ngoài tiêu chí ảnh thật, báo cáo của scripts/validate_network_artifact.py
    phải đạt và ghi đúng mã băm của file lịch sử đang có (file bị thay sau khi kiểm thì không công nhận)."""
    history_path, validation_path = abs_path(NETWORK_FLOWER_HISTORY_JSON), abs_path(NETWORK_ARTIFACT_VALIDATION_JSON)
    try:
        raw = history_path.read_bytes()
        history = json.loads(raw.decode("utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(history, dict) or not isinstance(validation, dict) or validation.get("ok") is not True:
        return None
    # core.autocrlf=true và git archive có thể đổi LF/CRLF của file JSON: cùng nội dung ở dạng LF hay CRLF đều được công nhận
    lf = raw.replace(b"\r\n", b"\n")
    if (validation.get("details") or {}).get("metrics_sha256") not in {hashlib.sha256(v).hexdigest() for v in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
        return None
    return history if network_history_is_real(history) else None
