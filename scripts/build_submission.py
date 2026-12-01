"""Dựng thư mục nộp bài theo bố cục của khoa, chép từ repo (repo không bị đổi).

    python -X utf8 scripts/build_submission.py --out D:\\CropFed_NopBai [--name CropFed] [--dry-run] [--force]

Kết quả:
    <out>/<tên phần mềm>/SETUP      hướng dẫn cài, bộ cài, dữ liệu kết quả (artifacts), tài liệu triển khai
    <out>/<tên phần mềm>/SOURCE     mã nguồn, test, tập tin chạy (.bat), dữ liệu thử nhỏ
    <out>/<tên phần mềm>/DATABASE   lược đồ và tệp SQLite rỗng của tính năng học cộng đồng
    <out>/THESIS                    tài liệu văn bản của đồ án + gói kết quả huấn luyện pc_v3_ket_qua (mã nguồn, cấu hình, bảng, biểu đồ)

Danh sách chép là danh sách cho phép (không quét cả repo): không có `.venv`, `runs/`, bộ dữ liệu gốc, `__pycache__`.
`--dry-run` chỉ in kế hoạch. Tệp có trong danh sách mà không tồn tại trên máy này được báo ở cuối (không dừng chương trình).
"""
from __future__ import annotations

import argparse
import fnmatch
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import registry as reg  # noqa: E402

SETUP, SOURCE, DATABASE, THESIS = "SETUP", "SOURCE", "DATABASE", "THESIS"

# Tên không bao giờ được chép, ở bất kỳ độ sâu nào.
EXCLUDED_NAMES = ("__pycache__", ".pytest_cache", ".venv", ".git", "*.pyc", "*.pyo", "Thumbs.db")

# Trong artifacts/: thư mục sinh ra lúc chạy, không phải dữ liệu kết quả.
ARTIFACT_RUNTIME_DIRS = (
    reg.NETWORK_LIVE_DIR, f"{reg.ARTIFACTS_DIR}/network_run_logs", reg.REPORT_EXPERIMENTS_DIR, reg.WEB_RUNS_DIR,
    reg.DEMO_RUNS_DIR, reg.SMOKE_CHECKPOINTS_DIR, f"{reg.COMMUNITY_FL_DIR}/state",
)

SOURCE_DIRS = ("web", "src", "scripts", "flower_deploy", "configs", "tests", "deploy/lan_client", "deploy/client_package")
SOURCE_FILES = ("pyproject.toml", "requirements.txt", "requirements-train.txt", "requirements-flower.txt", "README.md", "PROJECT_STATUS.md",
                ".env.example", "pyrefly.toml", ".gitattributes",
                "CHAY_FLOWER_DOC_LAP_MAY1.bat", "CHAY_FLOWER_DOC_LAP_MAY2.bat", "DEMO_FLOWER.bat", "DEMO_NHANH.bat", "DEMO_TUNG_MUC.bat", "DO_2_MAY.bat")
# Dữ liệu thử nhỏ, giữ đúng đường dẫn tương đối để CAI_DAT.bat chép nguyên khối vào SOURCE.
# Web chỉ đọc suite.json và ba cách chia label01/label1/label100 (web/routers/monitoring.py, training.py); các cách chia khác và source_cache.json (13 MB) bỏ.
PARTITIONS = "data/partitions_stage2_scratch_v3"
SAMPLE_DATA = ("data/demo_images", f"{PARTITIONS}/suite.json", f"{PARTITIONS}/label01", f"{PARTITIONS}/label1", f"{PARTITIONS}/label100",
               "data/dataset_manifest.json", "tmp/flower_mini", "tmp/speedtest")

SETUP_DOCS = ("RUNBOOK.md", "SERVER_DEPLOY_20261005.md", "AWS_DEPLOYMENT_GUIDE.md", "THAY_MO_HINH_WEB.md", "TICH_HOP_INT8_PC_V3.md",
              "MODEL_REGISTRY.md", "WEB_DEMO_GD1_GD2.md", "HUONG_DAN_DEMO_THU_CONG.md", "HUONG_DAN_DO_TOC_DO_LAN.md", "HUONG_DAN_CHUP_ANH.md")
THESIS_DOCS = ("REFERENCES_IEEE.md", "EXPERIMENT_PROTOCOL.md", "DATASET_V4.md", "ARCHITECTURE.md", "COMMUNITY_FL.md",
               "GD4_NEN_LUONG_TU_HOA_2026-10-26.md", "KIEM_CHUNG_PHAN_TAN_TAP_TRUNG.md", "TONG_HOP_FEDERATED_LEARNING.md",
               "CAU_HOI_BAO_VE_2026-10-19.md", "CONG_TU_CHOI_ANH_KHONG_PHAI_LA.md", "DANH_GIA_DU_LIEU_MO_HINH_FEDAVG_2026-10-21.md",
               "NEXT_TRAINING_PLAN.md", "REVIEW_HOAN_THIEN_2026-10-25.md", "REPORT_WORD_WEB_2026-10-20.md", "Bao-cao-tien-do-do-an.docx")
THESIS_DIRS = ("docs/bao_cao_web_20261129", "docs/yeu_cau")

# Gói kết quả huấn luyện do nhóm PC giao (mô hình, mã nguồn, cấu hình, bảng kết quả, biểu đồ, đặc tả).
PC_PACKAGE_DIR = "docs/pc_v3_ket_qua"
# Vai trò mô hình trong gói PC mà 13 checkpoint đã nằm trong SETUP/artifacts/model_bundles/pc_v3_s42 (cùng SHA-256).
PC_ROLES_IN_WEB_BUNDLE = ("centralized_adamw", "centralized_sgd", "fedavg", "scaffold", "local", "int8_dynamic_linear")
# Ba thuật toán chịu non-IID chưa có trên web: giữ checkpoint kèm model_info.json + validation_metrics.json.
PC_ROLES_ONLY_HERE = ("fedprox", "moon", "scaffold_bn")


@dataclass(frozen=True)
class Item:
    source: Path | None          # None: tệp sinh ra (nội dung nằm ở `text`)
    target: str                  # đường dẫn tương đối trong thư mục đầu ra
    text: str | None = None


def is_excluded(path: Path) -> bool:
    return any(fnmatch.fnmatch(part, pattern) for part in path.parts for pattern in EXCLUDED_NAMES)


def walk(relative: str, skip_prefixes: tuple[str, ...] = ()) -> list[Path]:
    """Mọi tệp dưới `relative` (hoặc chính nó nếu là tệp), bỏ tên bị loại và các thư mục `skip_prefixes`."""
    base = ROOT / relative
    if base.is_file():
        return [base]
    out = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or is_excluded(path.relative_to(ROOT)):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(rel == p or rel.startswith(p + "/") for p in skip_prefixes):
            continue
        out.append(path)
    return out


def copy_items(relative: str, target_root: str, skip_prefixes: tuple[str, ...] = ()) -> list[Item]:
    return [Item(p, f"{target_root}/{p.relative_to(ROOT).as_posix()}") for p in walk(relative, skip_prefixes)]


def schema_sql() -> str:
    """Lược đồ SQLite do chính CommunityStore tạo (một nguồn duy nhất), không viết lại bằng tay."""
    from web.services.community_store import CommunityStore

    conn = sqlite3.connect(":memory:")
    try:
        CommunityStore._create_schema(conn)
        statements = [row[0] for row in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    finally:
        conn.close()
    return "-- Lược đồ CSDL học cộng đồng (sinh bởi scripts/build_submission.py từ web/services/community_store.py)\n" + ";\n\n".join(statements) + ";\n"


def write_empty_database(path: Path) -> None:
    from web.services.community_store import CommunityStore

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        CommunityStore._create_schema(conn)
        conn.commit()
    finally:
        conn.close()


SETUP_GUIDE = """# Hướng dẫn cài đặt và chạy {name}

## 1. Yêu cầu máy
- Windows 10/11 (đã chạy thử), Python 3.11, khoảng 6 GB trống, RAM từ 8 GB.
- Có mạng khi cài (pip tải PyTorch). Chạy web và chẩn đoán ảnh không cần GPU.

## 2. Cài đặt
1. Giải nén cả thư mục `{name}`, giữ nguyên ba thư mục SETUP, SOURCE, DATABASE.
2. Bấm đúp `SETUP\\CAI_DAT.bat`. Tập tin này làm lần lượt: tạo môi trường `.venv` trong SOURCE, cài thư viện từ `SOURCE\\requirements.txt`,
   chép dữ liệu kết quả (`SETUP\\artifacts`) và dữ liệu thử (`SOURCE\\du_lieu_thu`) vào đúng chỗ trong SOURCE.
3. Muốn dùng CSDL cộng đồng có sẵn lược đồ: chép `DATABASE\\community.sqlite3` vào `SOURCE\\artifacts\\community_fl\\state\\`.
   Không chép cũng được, web tự tạo CSDL ở lần chạy đầu.

## 3. Chạy web
Bấm đúp `SETUP\\CHAY_WEB.bat`, mở `http://127.0.0.1:8088`. Trang quản trị ở `/quan-tri`
(đặt mật khẩu bằng biến `COMMUNITY_ADMIN_TOKEN`, xem `SOURCE\\.env.example`).

## 4. Chạy Flower trên hai máy (giữ nguyên số liệu đã báo cáo)
- Máy 1: `SOURCE\\CHAY_FLOWER_DOC_LAP_MAY1.bat`. Máy 2: `SOURCE\\CHAY_FLOWER_DOC_LAP_MAY2.bat`.
- Trình tự chi tiết và cách đo tốc độ mạng: `tai_lieu\\HUONG_DAN_DEMO_THU_CONG.md`, `tai_lieu\\HUONG_DAN_DO_TOC_DO_LAN.md`.

## 5. Kiểm thử
```
cd SOURCE
.venv\\Scripts\\python.exe -m pytest tests -q
```
Chạy theo nhóm nếu máy ít RAM (bộ test mạng Flower mở nhiều tiến trình cùng lúc).

## 6. Dữ liệu ảnh gốc
Bộ ảnh huấn luyện quá lớn để kèm theo, nguồn tải nằm ở `THONG_TIN_DATASET.txt`. Web, chẩn đoán ảnh và các số trong báo cáo chạy
được mà không cần bộ ảnh gốc; chỉ việc huấn luyện lại mới cần.

## 7. Sơ đồ triển khai
```mermaid
flowchart LR
    B[Trình duyệt người dùng] -->|HTTPS| N[nginx]
    N -->|127.0.0.1:8088| W[uvicorn web.app\\nFastAPI]
    W --> M[(artifacts\\ngói mô hình pc_v3_s42)]
    W --> D[(SQLite community.sqlite3\\nhọc cộng đồng)]
    W -->|khởi chạy| S[Flower SuperLink / máy chủ]
    C1[Máy khách 1\\nflower_deploy / client_app] -->|gRPC| S
    C2[Máy khách 2] -->|gRPC| S
```
- Web, mô hình và CSDL chạy trên một máy chủ; Flower là thành phần tách riêng, hai máy khách nối tới máy chủ qua mạng LAN.
- Triển khai lên máy chủ Linux: dùng `deploy\\cropfed-demo.service` (systemd) và `deploy\\nginx-community.conf`;
  các bước và nhật ký triển khai thật nằm ở `tai_lieu\\SERVER_DEPLOY_20261005.md`.
"""

SETUP_INSTALL_BAT = r"""@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "SETUP_DIR=%~dp0"
set "SRC=%SETUP_DIR%..\SOURCE"
pushd "%SRC%"
if errorlevel 1 (echo [LOI] Khong thay thu muc SOURCE canh SETUP. & exit /b 1)

where py >nul 2>nul
if errorlevel 1 (echo [LOI] Chua cai Python 3.11 ^(lenh py khong co^). & popd & exit /b 1)

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Tao moi truong .venv
  py -3.11 -m venv .venv || (echo [LOI] Tao .venv that bai & popd & exit /b 1)
)
echo [2/4] Cai thu vien ^(PyTorch kha nang vai tram MB^)
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo [LOI] pip install that bai & popd & exit /b 1)

echo [3/4] Chep du lieu ket qua vao SOURCE\artifacts
robocopy "%SETUP_DIR%artifacts" "%SRC%\artifacts" /E /NFL /NDL /NJH /NJS >nul
if errorlevel 8 (echo [LOI] Chep artifacts that bai & popd & exit /b 1)

echo [4/4] Chep du lieu thu vao SOURCE
robocopy "%SRC%\du_lieu_thu" "%SRC%" /E /NFL /NDL /NJH /NJS >nul
if errorlevel 8 (echo [LOI] Chep du_lieu_thu that bai & popd & exit /b 1)

echo Xong. Chay web bang SETUP\CHAY_WEB.bat
popd
exit /b 0
"""

SETUP_RUN_BAT = r"""@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0..\SOURCE"
if not exist ".venv\Scripts\python.exe" (echo [LOI] Chua cai dat. Chay SETUP\CAI_DAT.bat truoc. & popd & exit /b 1)
set "PYTHONPATH=%CD%"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=1"
echo Web: http://127.0.0.1:8088   ^(Ctrl+C de dung^)
".venv\Scripts\python.exe" -m uvicorn web.app:app --host 127.0.0.1 --port 8088
popd
"""

DATASET_INFO = """THÔNG TIN BỘ DỮ LIỆU ẢNH (không kèm theo vì dung lượng lớn)

Mô hình học trên ảnh lá cây 38 lớp (cây + bệnh). Nguồn gốc đầy đủ, giấy phép và cách ghép: SOURCE\\README.md,
SETUP\\tai_lieu\\ (xem DATASET_V4 trong THESIS\\DATASET_V4.md) và SOURCE\\configs\\external_sources.yaml.

- PlantVillage: ảnh lá chụp trong phòng, nguồn công khai (xem SOURCE\\data\\dataset_manifest.json, đi kèm trong du_lieu_thu).
- PlantDoc: ảnh lá chụp ngoài đồng.
- Các bộ Mendeley Data, Zenodo, 4TU, Hugging Face (liệt kê link ở THESIS\\DATASET_V4.md).

Dựng lại bộ dữ liệu: SOURCE\\scripts\\fetch_external_sources.py, import_external_source.py, build_release_v4.py (thứ tự trong SOURCE\\README.md).
Dữ liệu thử đi kèm (SOURCE\\du_lieu_thu): ảnh minh họa chẩn đoán, phân hoạch client mẫu và hai client nhỏ cho demo Flower.
"""

DATABASE_README = """# DATABASE

Chỉ có một CSDL: SQLite, dùng cho tính năng học liên kết cộng đồng (mỗi người vào web là một máy khách).

- `schema.sql`: lược đồ bảy bảng (meta, heads, rounds, codes, participants, updates, events), sinh từ chính mã
  `web/services/community_store.py` nên luôn khớp mã nguồn.
- `community.sqlite3`: CSDL rỗng đã có đủ bảng, không chứa dữ liệu người dùng.
- Vị trí khi chạy: `artifacts/community_fl/state/community.sqlite3` (đổi bằng biến môi trường `COMMUNITY_STATE_DIR`).
  Web tự tạo tệp ở lần dùng đầu nếu chưa có. Trọng số đầu phân loại từng phiên bản lưu cạnh đó trong `heads/vNNNNNN.npz`.
- Các tệp JSON trong `SETUP\\artifacts` (registry, bằng chứng, chỉ số) là dữ liệu kết quả đọc-chỉ, không phải CSDL.
"""

PC_PACKAGE_README = """# Gói kết quả huấn luyện PC v3 (đợt 2-3)

Thư mục này gom **mô hình đã huấn luyện, bảng kết quả, mã nguồn và cấu hình** của đợt chạy trên máy PC
(release dữ liệu `pv_pd_v3`, MobileNetV3-Small, 38 lớp, 5 client).
Trục so sánh xuyên suốt của đề tài: **Tập trung (trần) - FedAvg (hệ thống xây dựng) - Local-only (sàn)**,
trên cùng tập kiểm định.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `models/` | 16 mô hình: Central AdamW / SGD, FedAvg, FedProx, MOON, SCAFFOLD, SCAFFOLD-BN, Local-only (5 client), 4 mô hình int8 động. Mỗi thư mục có `model_info.json` (nguồn run, SHA-256) và `validation_metrics.json` (theo nguồn PlantVillage / PlantDoc, `crop_accuracy`). |
| `results/` | `KET_QUA_TONG_HOP_PC.md/.json` (các câu bắt buộc và bảng P6), E1 (công bằng giữa client), E1 phase D, E2/E3, E4 (client drift theo vòng), E5 (lượng tử hóa), R-DIAG, P6 (`p6/P6_RESULT.json`), `noniid_deploy_select_20261109.json`. |
| `code/` | Mã đã sinh ra các số trên (xem `code/CODE_MANIFEST.json`). |
| `configs/` | Cấu hình FedAvg (q17, q18), cấu hình R-DIAG, đặc tả phân hoạch non-IID. |
| `docs/specs/` | Các đặc tả đã đăng ký trước khi chạy (E1, E4, E5, E2/E3, R-DIAG, FLW, P6 và phụ lục). |
| `kiem_lai_web/` | Bảng đối chiếu 117 phép so giữa số web tính lại trên CPU và số nhóm PC công bố (0 phép lệch quá dung sai 0,002). |

Mọi mô hình trong gói: α = 0,1, seed 42, round/epoch cuối (quy tắc `checkpoint_last`), trừ khi `model_info.json` ghi khác.
Số trong `validation_metrics.json` là **số trên tập kiểm định (4.613 ảnh: PlantVillage 4.344 + PlantDoc 269)**,
tính lại từ logit đã lưu; không phải kết quả test cuối.

## Về các tệp checkpoint trong thư mục nộp này

- **13 checkpoint của gói web** (Central AdamW/SGD, FedAvg, SCAFFOLD, Local-only 00-04, 4 bản int8) **không** nằm trong
  `THESIS/pc_v3_ket_qua/models/` mà nằm ở `SETUP/artifacts/model_bundles/pc_v3_s42/` — cùng tệp, cùng SHA-256,
  dùng trực tiếp bởi web. Không chép trùng để bản nộp không thừa ~100 MB.
- **Ba checkpoint chỉ có ở đây**: `models/fedprox/`, `models/moon/`, `models/scaffold_bn/` — ba thuật toán chịu non-IID
  chưa được đưa lên web. Kèm `model_info.json` và `validation_metrics.json` để kiểm chứng lại.

## Cài đặt và tái lập

- Python 3.11.9, torch 2.6.0+cu124, Windows 11, GPU RTX 2060 SUPER (8 GiB). Suy luận CPU cũng chạy được.
- Mã trong `code/` đã được thay đường dẫn tuyệt đối bằng đường dẫn tương đối hoặc `<WORKSPACE_ROOT>`; khi chạy lại,
  thay `<WORKSPACE_ROOT>` bằng thư mục gốc làm việc của bạn. `CODE_MANIFEST.json` ghi SHA-256 gốc và SHA-256 sau khi thay đường dẫn.
- Sinh lại phân hoạch non-IID: đặc tả `configs/partition_spec_v4.json` (12 kịch bản), `configs/PARTITION_SPEC_V5_SUPPLEMENT.json`
  và khóa SHA `configs/PARTITION_V5_LOCK.json`; mã bổ sung α = 100 là `code/partition/gen_alpha100_v5.py`.
  Lưu ý trung thực: bộ sinh gốc `generate_partitions_v4.py` không kèm theo gói, nên không sinh lại được từ đầu nếu không có bản đó.
- Bộ dữ liệu ảnh (`pv_pd_v3`) không kèm theo; web, chẩn đoán ảnh và mọi số trong báo cáo chạy được mà không cần bộ ảnh gốc.

Lệnh sinh lại từng bảng (chạy từ thư mục gốc làm việc, với `python -I -B`):

| Bảng | Lệnh |
|---|---|
| E1 (độ chính xác theo client, công bằng) | `code/pc_r9/e1_fairness.py <out_dir>` |
| E4 (client drift theo vòng) | `code/pc_r9/e4_divergence_r2.py <out_dir>` |
| E5 (lượng tử hóa int8) | `code/pc_r9/e5_int8.py` - xem `docs/specs/E5_SPEC.md` |
| E2/E3 (suy luận chung, rồi phân tích) | `code/pc_r9/e23_predict.py <out_dir>` rồi `code/pc_r9/e23_analysis.py` |
| Danh sách mô hình cho P6 | `code/pc_r9/build_p6_list.py <out_json>` |
| P6 (test cuối, chạy đúng một lần) | `code/pc_r9/p6_final_test_v3.py {dryrun|final|analysis_only} <out_dir> <cache_dir> <list_json> <list_sha>` |
| Hình báo cáo | `code/pc_r9/make_report_figures.py <thư mục pc_v3_ket_qua>` |

## Kết quả chính

Chi tiết và bảng đầy đủ: `results/KET_QUA_TONG_HOP_PC.md`. Mọi ô có seed là trung bình ± độ lệch chuẩn.

- **Giải pháp được chọn trên validation:** SCAFFOLD (α = 0,1, 3 seed): G = 0,9008 ± 0,0157, so với FedAvg 0,8829 ± 0,0034 (dG = +0,0179).
- **Test cuối P6 (chạy một lần, mô tả):** trên EXT-FINAL (ảnh hiện trường, ngoài miền, 7 lớp) accuracy mọi nhóm từ 3 seed trở lên
  nằm trong 0,10-0,17, tức mô hình **không tổng quát hóa tốt** ra ảnh hiện trường.
- **Tập legacy:** PD-172, PD-463 và PV-legacy là "legacy test đã dùng 3 lần (Q5 / Q6 / Q11b)".
- **int8 động (chỉ lớp Linear):** file TorchScript 4,36 so với 6,24 MB (-30%), macro-F1 validation thay đổi <= 0,0015.
  Lượng tử hóa tĩnh sụp đổ (macro-F1 0,03-0,06) nên không đưa vào.
- **E2 (PlantDoc, 269 ảnh):** không bác bỏ H0 sau Holm (min p_holm 0,135).
- **E3:** FedAvg 40 vòng truyền 3,1x dung lượng ảnh thô (2.510 MB so với 806 MB) - không phải tiết kiệm băng thông.
- **FLW-A:** 3/3 seed bit-exact (40 round + checkpoint cuối); `flower_exact` là cổng tương đương của điều phối và truyền tải.

## An toàn dữ liệu

Gói này không chứa ảnh, manifest dữ liệu, tên ảnh của tập ngoài (EXT), logit của P6 hay checkpoint ngoài 16 mô hình ở `models/`.
Tập kiểm thử cuối chỉ được mở một lần trong P6.

Bản gốc của gói: nhánh `pc-v3-ket-qua-20261110` (commit `16f0be1a4`), mã băm `import_manifest.json` = `5b21a33d04fca8a0...`.
"""


def add_pc_package(items: list[Item], missing: list[str]) -> None:
    """Gói kết quả huấn luyện của nhóm PC -> THESIS/pc_v3_ket_qua/.

    Mọi tệp .pt của gói nằm trong `models/`. 13 checkpoint đã có trong SETUP/artifacts/model_bundles/pc_v3_s42 (cùng SHA-256)
    nên không chép lại: chép trùng làm thư mục nộp nặng thêm ~100 MB. Ba checkpoint thuật toán chịu non-IID
    (FedProx, MOON, SCAFFOLD-BN) chưa có trên web nên được giữ lại kèm `model_info.json` + `validation_metrics.json`.
    """
    base = ROOT / PC_PACKAGE_DIR
    if not base.exists():
        missing.append(PC_PACKAGE_DIR)
        return
    for path in walk(PC_PACKAGE_DIR):
        rel = path.relative_to(base).as_posix()
        if path.suffix == ".pt" and pc_checkpoint_role(rel) in PC_ROLES_IN_WEB_BUNDLE:
            continue  # trùng với gói trong SETUP
        items.append(Item(path, f"{THESIS}/pc_v3_ket_qua/{rel}"))


def pc_checkpoint_role(relative: str) -> str | None:
    """Vai trò mô hình của một đường dẫn .pt trong `models/` của gói PC, ví dụ `local/client_00/checkpoint_best.pt` -> 'local'."""
    parts = relative.split("/")
    if len(parts) < 3 or parts[0] != "models":
        return None
    return parts[1]


def build_plan(name: str = "CropFed") -> tuple[list[Item], list[str]]:
    items: list[Item] = []
    missing: list[str] = []
    app = name

    def add_copy(relative: str, target_root: str, skip: tuple[str, ...] = ()) -> None:
        if not (ROOT / relative).exists():
            missing.append(relative)
            return
        items.extend(copy_items(relative, target_root, skip))

    for d in SOURCE_DIRS:
        add_copy(d, f"{app}/{SOURCE}")
    for f in SOURCE_FILES:
        add_copy(f, f"{app}/{SOURCE}")
    for d in SAMPLE_DATA:
        add_copy(d, f"{app}/{SOURCE}/du_lieu_thu")

    add_copy(reg.ARTIFACTS_DIR, f"{app}/{SETUP}", ARTIFACT_RUNTIME_DIRS)
    for d in ("cropfed-demo.service", "nginx-community.conf"):
        add_copy(f"deploy/{d}", f"{app}/{SETUP}")
    for doc in SETUP_DOCS:
        if (ROOT / "docs" / doc).is_file():
            items.append(Item(ROOT / "docs" / doc, f"{app}/{SETUP}/tai_lieu/{doc}"))
        else:
            missing.append(f"docs/{doc}")
    items += [Item(None, f"{app}/{SETUP}/HUONG_DAN_CAI_DAT.md", SETUP_GUIDE.format(name=name)),
              Item(None, f"{app}/{SETUP}/CAI_DAT.bat", SETUP_INSTALL_BAT),
              Item(None, f"{app}/{SETUP}/CHAY_WEB.bat", SETUP_RUN_BAT),
              Item(None, f"{app}/{SETUP}/THONG_TIN_DATASET.txt", DATASET_INFO),
              Item(None, f"{app}/{DATABASE}/schema.sql", schema_sql()),
              Item(None, f"{app}/{DATABASE}/README.md", DATABASE_README),
              Item(None, f"{app}/{DATABASE}/community.sqlite3", None),
              Item(None, f"{THESIS}/pc_v3_ket_qua/README.md", PC_PACKAGE_README)]

    for doc in THESIS_DOCS:
        if (ROOT / "docs" / doc).is_file():
            items.append(Item(ROOT / "docs" / doc, f"{THESIS}/{doc}"))
        else:
            missing.append(f"docs/{doc}")
    for d in THESIS_DIRS:
        base = ROOT / d
        if not base.exists():
            missing.append(d)
            continue
        for path in walk(d):
            items.append(Item(path, f"{THESIS}/{path.relative_to(ROOT / 'docs').as_posix()}"))
    add_pc_package(items, missing)
    return items, missing


def human(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
        size /= 1024
    return str(size)


def write_all(items: list[Item], out: Path) -> None:
    for item in items:
        destination = out / item.target
        destination.parent.mkdir(parents=True, exist_ok=True)
        if item.source is not None:
            shutil.copy2(item.source, destination)
        elif item.text is not None:
            destination.write_text(item.text, encoding="utf-8", newline="\r\n" if destination.suffix == ".bat" else "\n")
        else:
            write_empty_database(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="thư mục đầu ra (nên nằm ngoài repo)")
    parser.add_argument("--name", default="CropFed", help="tên phần mềm, tên thư mục gốc của phần mềm")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch")
    parser.add_argument("--force", action="store_true", help="xóa thư mục đầu ra đã có")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if ROOT == out or ROOT in out.parents:
        print("[build_submission] thư mục đầu ra nằm trong repo: đặt ngoài repo để khỏi lẫn vào git", file=sys.stderr)
        return 2
    items, missing = build_plan(args.name)

    totals: dict[str, list[int]] = {}
    for item in items:
        top = "/".join(item.target.split("/")[: 2 if item.target.startswith(args.name + "/") else 1])
        size = item.source.stat().st_size if item.source is not None else len((item.text or "").encode("utf-8"))
        bucket = totals.setdefault(top, [0, 0])
        bucket[0] += 1
        bucket[1] += size
    for top, (count, size) in sorted(totals.items()):
        print(f"  {top:<24} {count:>5} tệp  {human(size):>10}")
    print(f"  {'TỔNG':<24} {sum(c for c, _ in totals.values()):>5} tệp  {human(sum(s for _, s in totals.values())):>10}")
    for relative in missing:
        print(f"[cảnh báo] không có trên máy này, bỏ qua: {relative}")
    if not (ROOT / reg.COMMUNITY_FEATURE_MODEL_ONNX).is_file():
        print("[cảnh báo] thiếu artifacts/community_fl/feature_model.onnx: chạy scripts/export_community_feature_model.py trước khi nộp")
    if args.dry_run:
        return 0

    if out.exists():
        if not args.force:
            print(f"[build_submission] {out} đã có; thêm --force để xóa và dựng lại", file=sys.stderr)
            return 2
        shutil.rmtree(out)
    write_all(items, out)
    print(f"[build_submission] xong: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
