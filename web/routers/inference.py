"""Router inference: dual inference, mọi mô hình của gói một lần, PlantVillage reference, demo evidence, compare."""
from __future__ import annotations

import io
import logging
import time
from typing import Any, Dict, Optional

from fastapi import File, HTTPException, Query, UploadFile
from fastapi.routing import APIRouter
from PIL import Image
from starlette.concurrency import run_in_threadpool

from src import bundle, registry as reg
from src.common.image_io import to_rgb
from web.demo_evidence import PROTOCOL_ID, load_evidence
from web.services import evidence_service, final_test_service, model_service, verification_service

router = APIRouter()
logger = logging.getLogger(__name__)


# Mọi mô hình của gói đang dùng: (khóa hiển thị, model_id trong registry); tên và id lấy từ import_manifest.json của gói
ALL_MODELS = tuple(reg.WEB_REGISTRY_IDS.items())
# Khóa hiển thị của các mô hình int8 (TorchScript lượng tử hóa): lỗi của chúng không được làm hỏng kết quả của mô hình fp32.
INT8_MODELS = frozenset(spec["model_id"] for spec in bundle.model_specs(bundle.load_manifest()) if spec["format"] == bundle.FORMAT_TORCHSCRIPT_INT8)
INT8_NO_GRADCAM = "Bản int8 không có Grad-CAM (mô hình lượng tử hóa không có gradient); hãy xem Grad-CAM của mô hình fp32 gốc."
# Giới hạn ảnh tải lên. MAX_UPLOAD_BYTES phải khớp MAX_UPLOAD_BYTES trong web/static/js/pages/diagnosis.js
# (tests/test_web_static_frontend.py kiểm hai số này bằng nhau). Mô hình chỉ cần 224 px nên 40 triệu điểm ảnh là dư.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SCIENTIFIC_STATUS = {
    "evidence_level": "published_artifact_hash_verified",
    "overall_scientific_valid": False,
    "reason": ("Checkpoint đã kiểm SHA-256 trước khi nạp. Một ảnh tải lên không phải phép đo độ chính xác; "
               "xác suất thô chưa hiệu chuẩn. Tái đánh giá và test giữ riêng (nếu có báo cáo khớp) xem ở /api/evidence/summary."),
}


def _check_crop(crop: Optional[str]) -> None:
    """`crop` do người dùng chọn: chỉ nhận tên loại cây có trong taxonomy 38 lớp."""
    if crop:
        evidence = _gated_evidence()
        classes = evidence.get("classes") if evidence.get("available") else None
        known = {c.split("___", 1)[0] for c in (classes or model_service.known_classes())}
        # Không có danh sách lớp nào để đối chiếu thì từ chối thay vì cho qua (fail-closed), và không phản chiếu chuỗi người dùng gửi.
        if not known or crop not in known:
            raise HTTPException(status_code=400, detail="crop không thuộc các loại cây của taxonomy 38 lớp.")


def _predict(model_id: str, image: Image.Image, temperature: Optional[float] = None, crop: Optional[str] = None) -> Dict[str, Any]:
    """Cửa duy nhất tới model: lỗi registry/cổng được đổi thành HTTP có lý do rõ ràng."""
    try:
        return model_service.predict(model_id, image, temperature, crop or None)
    except model_service.UnknownModel as exc:
        # model_id do server tự suy ra từ lựa chọn đã kiểm; thiếu nghĩa là registry chưa được sinh đúng
        raise HTTPException(status_code=503, detail=f"Registry chưa có model: {exc} — chạy scripts/update_status.py") from exc
    except model_service.ModelNotAllowed as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except model_service.RegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _explain(model_id: str, image: Image.Image, class_name: str) -> Dict[str, Any]:
    try:
        return model_service.explain(model_id, image, class_name)
    except (model_service.UnknownModel, model_service.ModelNotAllowed, model_service.RegistryUnavailable) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        # ví dụ bản int8 không có Grad-CAM: lý do đã được viết rõ ở nơi ném lỗi, trả nguyên văn cho giao diện
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _predict_isolating_int8(key: str, registry_id: str, image: Image.Image, temperature: Optional[float], crop: Optional[str]) -> Dict[str, Any]:
    """fp32: lỗi đi tiếp (fail-closed như trước). int8 là biến thể phụ: lỗi của nó chỉ ghi vào mục của nó, các mô hình khác vẫn có kết quả."""
    if key not in INT8_MODELS:
        return _predict(registry_id, image, temperature, crop)
    try:
        return _predict(registry_id, image, temperature, crop)
    except (ValueError, RuntimeError, OSError, HTTPException) as exc:
        logger.warning("Mô hình int8 %s không chạy được: %s", key, exc)
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        return {"ready": False, "model_id": key, "error": f"Bản int8 chưa chạy được: {detail}"}


def _reject_oversized(data: bytes) -> None:
    """Gọi sau khi đọc tối đa MAX_UPLOAD_BYTES + 1 byte: dư một byte nghĩa là tệp vượt giới hạn (không đọc hết vào RAM)."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Ảnh vượt giới hạn {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. Hãy chọn ảnh nhỏ hơn.")


def _reject_too_many_pixels(size: tuple[int, int]) -> None:
    """Kiểm trên kích thước đọc từ header (chưa giải mã) để ảnh nén cực lớn không làm cạn RAM khi giải mã."""
    pixels = size[0] * size[1]
    if pixels > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"Ảnh có {pixels / 1_000_000:.0f} triệu điểm ảnh, vượt giới hạn {MAX_IMAGE_PIXELS // 1_000_000} triệu. Hãy thu nhỏ ảnh trước khi tải lên.",
        )


def _read_image(file: UploadFile) -> Image.Image:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    _reject_oversized(data)
    try:
        image = Image.open(io.BytesIO(data))  # mở lười: chỉ đọc header
        size = image.size
    except Exception:
        raise HTTPException(status_code=400, detail="File tải lên không phải là ảnh hợp lệ")
    _reject_too_many_pixels(size)
    try:
        return to_rgb(image)
    except Exception:
        raise HTTPException(status_code=400, detail="File tải lên không phải là ảnh hợp lệ")


def _check_true_class(true_class: Optional[str]) -> None:
    if true_class:
        classes = model_service.known_classes()
        if classes and true_class not in classes:
            raise HTTPException(status_code=400, detail="true_class không thuộc 38 lớp của taxonomy.")


def _temperatures() -> Dict[str, float]:
    """T đã kiểm danh tính (báo cáo tái đánh giá khớp bundle); rỗng nếu không có — khi đó không có khối `calibrated`."""
    return evidence_service.temperatures(_gated_evidence())


@router.get("/api/models")
def get_models() -> Dict[str, Any]:
    """Các model được phép dùng trên web (đã qua 5 điều kiện của registry), kèm nhãn Demo/Tham chiếu."""
    models = model_service.list_models()
    return {"available": bool(models), "count": len(models), "models": models}


def _gated_evidence() -> Dict[str, Any]:
    """Số liệu đối chứng chỉ ra khi registry cho phép CẢ bộ; ngược lại giữ lại toàn bộ kèm lý do (không lọc nửa vời)."""
    ok, reasons = model_service.bundle_gate()
    if not ok:
        return {
            "available": False,
            "protocol_id": PROTOCOL_ID,
            "evidence_level": "withheld_by_registry_gate",
            "reason": "Cổng registry chặn bộ đối chứng — " + "; ".join(reasons),
            "scientific_stage2_complete": False,
            "models": [],
        }
    return load_evidence()


@router.get("/api/demo/evidence")
def get_demo_evidence() -> Dict[str, Any]:
    return _gated_evidence()


@router.get("/api/evidence/summary")
def get_evidence_summary() -> Dict[str, Any]:
    """Bằng chứng cho trang trình bày: tái đánh giá, PlantDoc theo lớp, hiệu chuẩn, shard, audit rò rỉ, checklist.

    Mỗi phần fail-closed riêng; toàn bộ phần có số liệu mô hình chỉ ra khi cổng registry cho phép CẢ bộ."""
    return evidence_service.summary(_gated_evidence())


@router.get("/api/evidence/verification")
def get_evidence_verification() -> Dict[str, Any]:
    """So sánh phân tán/tập trung, lịch sử đo tốc độ, kiểm trọng số: endpoint riêng vì /api/evidence/summary đã gần trần kích thước."""
    return verification_service.build()


@router.get("/api/evidence/final-test")
def get_evidence_final_test() -> Dict[str, Any]:
    """Số kiểm thử cuối P6 do nhóm huấn luyện công bố (đồ án không chạy lại): thay phần tập giữ riêng khi gói chỉ đánh giá trên tập kiểm định."""
    return final_test_service.build()


@router.get("/api/compare")
def get_comparison_table(protocol_id: str = PROTOCOL_ID) -> Dict[str, Any]:
    """Return comparison data without inventing or silently trusting stale metrics."""
    if protocol_id != PROTOCOL_ID:
        raise HTTPException(status_code=400, detail="Protocol không có bộ đối chứng được kiểm hash.")
    evidence = _gated_evidence()
    if not evidence["available"]:
        return {"available": False, "reason": evidence["reason"], "rows": [], "models": []}
    rows = [
        {
            "model_id": model["model_id"],
            "model": model["name"],
            "phase": model["phase"],
            "method": model["method"],
            "source": source,
            "protocol_id": evidence["protocol_id"],
            "release_manifest_sha256": evidence["release_manifest_sha256"],
            "validation_manifest_sha256": evidence["validation_manifest_sha256"],
            "seed": evidence["seed"],
            "metric_source": evidence["metrics_source"],
            "evidence_level": evidence["evidence_level"],
            "branch": model["branch"],
            "commit": model["commit"],
            "checkpoint_sha256": model["checkpoint_sha256"],
            **model["metrics"][source],
        }
        for model in evidence["models"]
        for source in ("plantdoc", "plantvillage")
    ]
    return {
        "available": True,
        "protocol_id": evidence["protocol_id"],
        "evidence_level": evidence["evidence_level"],
        "release_manifest_sha256": evidence["release_manifest_sha256"],
        "validation_manifest_sha256": evidence["validation_manifest_sha256"],
        "seed": evidence["seed"],
        "rows": rows,
        "models": evidence["models"],
        "scientific_stage2_complete": False,
    }


@router.post("/api/inference/plantvillage")
async def run_plantvillage_reference(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Standalone PlantVillage reference; independent from FedAvg comparison.

    Hàm `async` nên thân nó chạy thẳng trên event loop: forward của torch phải đẩy sang threadpool,
    nếu không một ảnh đang suy luận sẽ chặn cả `/api/status` mà giao diện đang poll.
    (`/api/inference/all` và `/api/inference` là hàm đồng bộ nên FastAPI tự chạy trong threadpool.)"""
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    _reject_oversized(contents)
    try:
        with Image.open(io.BytesIO(contents)) as image:
            _reject_too_many_pixels(image.size)
            return await run_in_threadpool(_predict, "plantvillage_traced_reference", image)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Ảnh hoặc model PlantVillage không hợp lệ: {exc}") from exc


@router.get("/api/evidence/details")
def get_evidence_details() -> Dict[str, Any]:
    """Ma trận nhầm lẫn (val + test giữ riêng) và thư viện ảnh "sai mà tự tin"; fail-closed theo cùng cổng registry."""
    return evidence_service.details(_gated_evidence())


@router.get("/api/evidence/partitions")
def get_partition_schemes() -> Dict[str, Any]:
    """Phân bố lớp theo client của 12 cách chia trong release (chỉ dữ liệu; chỉ α=0,1 có mô hình đã huấn luyện)."""
    return evidence_service.partitions(_gated_evidence())


@router.post("/api/inference/all")
def run_all_inference(
    file: UploadFile = File(...),
    true_class: str | None = Query(None, description="Nhãn thật nếu biết (chỉ để giải thích shard, không ảnh hưởng dự đoán)"),
    explain: bool = Query(False, description="Kèm ảnh Grad-CAM cho lớp mà từng mô hình dự đoán"),
    crop: str | None = Query(None, description="Loại cây do người dùng chọn (vd Tomato): chỉ xét bệnh của cây đó"),
) -> Dict[str, Any]:
    """Một ảnh qua mọi mô hình của gói (mỗi mô hình đúng một lần, qua cổng registry). Hàm đồng bộ: FastAPI chạy trong threadpool
    nên poll /api/status không bị chặn khi đang suy luận. Mô hình fp32 lỗi thì cả yêu cầu lỗi (503); mô hình int8 lỗi thì chỉ mục của nó
    là `{"ready": false, "error": ...}`."""
    image = _read_image(file)
    _check_true_class(true_class)
    _check_crop(crop)
    temperatures = _temperatures()
    started = time.perf_counter()
    try:
        results = {key: _predict_isolating_int8(key, registry_id, image, temperatures.get(key), crop) for key, registry_id in ALL_MODELS}
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Artifact suy luận chưa sẵn sàng: {exc}") from exc
    predict_ms = (time.perf_counter() - started) * 1000
    explanations: Dict[str, Any] = {}
    if explain:
        started_explain = time.perf_counter()
        # Grad-CAM là phần phụ: lỗi của một mô hình chỉ ghi vào mục của mô hình đó, không bỏ các kết quả dự đoán
        for key, registry_id in ALL_MODELS:
            if results[key].get("model_format") == bundle.FORMAT_TORCHSCRIPT_INT8 or key in INT8_MODELS:
                explanations[key] = {"error": INT8_NO_GRADCAM}  # không gọi mô hình: bản lượng tử hóa không có gradient
                continue
            try:
                explanations[key] = _explain(registry_id, image, results[key]["predicted_class"])
            except HTTPException as exc:
                explanations[key] = {"error": str(exc.detail)}
            except Exception as exc:  # noqa: BLE001 — lỗi tính toán bất kỳ không được làm hỏng phần dự đoán
                explanations[key] = {"error": f"Không tạo được Grad-CAM: {type(exc).__name__}"}
        explain_ms = (time.perf_counter() - started_explain) * 1000
    return {
        "filename": file.filename,
        "protocol_id": PROTOCOL_ID,
        "scientific_status": SCIENTIFIC_STATUS,
        "order": [key for key, _ in ALL_MODELS],
        "models": results,
        "shard_context": {
            key: model_service.shard_context(key, results[key].get("top3") or [], true_class or None)
            for key, _ in ALL_MODELS if not key.startswith("centralized")   # Centralized (AdamW, SGD và bản int8) học trên toàn bộ ảnh, không có shard
        },
        "explain": explanations,
        "calibration_available": bool(temperatures),
        "timing_ms": {"predict": round(predict_ms, 1), **({"explain": round(explain_ms, 1)} if explain else {})},
    }


@router.post("/api/inference")
def run_dual_inference(
    file: UploadFile = File(...),
    federated_source: str = Query("fedavg"),
    true_class: str | None = Query(None, description="Nhãn thật của ảnh nếu biết (chỉ để giải thích shard, không ảnh hưởng dự đoán)"),
) -> Dict[str, Any]:
    """
    Inference song song độc lập (Dual Model) trên bộ checkpoint published demo
    (hash-verified qua web/demo_evidence.py):
    - Cột Centralized: model centralized của protocol published.
    - Cột Federated: fedavg hoặc local_00..04 cùng protocol.
    - Tuyệt đối không tráo đổi hay dùng chung một file TorchScript.
    """
    image = _read_image(file)
    if federated_source not in {"fedavg", *(f"local_{i:02d}" for i in range(5))}:
        raise HTTPException(status_code=400, detail=f"Chỉ chọn {reg.WEB_DISPLAY_NAMES['fedavg']} hoặc một trong năm Local-only cùng protocol.")
    _check_true_class(true_class)
    selected_id = reg.web_id(federated_source)
    temperatures = _temperatures()
    try:
        central = _predict(reg.web_id("centralized"), image, temperatures.get("centralized"))
        selected = _predict(selected_id, image, temperatures.get(federated_source))
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=f"Artifact suy luận chưa sẵn sàng: {exc}") from exc
    selected_name = reg.WEB_DISPLAY_NAMES[federated_source]
    return {
        "filename": file.filename,
        "federated_source": federated_source,
        "selected_model_name": selected_name,
        "protocol_id": PROTOCOL_ID,
        "scientific_status": SCIENTIFIC_STATUS,
        "centralized": central,
        "federated": selected,
        # Vì sao Local-only sai: shard huấn luyện của client đó có (hay không có) ảnh của lớp được dự đoán
        "shard_context": model_service.shard_context(federated_source, selected.get("top3") or [], true_class or None),
    }
