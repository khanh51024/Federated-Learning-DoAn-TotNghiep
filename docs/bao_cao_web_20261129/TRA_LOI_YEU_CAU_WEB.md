# Trả lời "Yêu cầu tài liệu và thông số ứng dụng web cho báo cáo cuối"

- **Ngày thực hiện / đo đạc:** `2026-11-27` và `2026-11-28` (lượt chạy thật Flower 2 laptop ở Mục 2.3 thực hiện lúc `00:04–00:16` ngày `2026-11-28` giờ VN / `2026-11-27T17:04–17:16Z`; hạn giao: trưa `29-11-2026`)
- **Trạng thái tổng quát:** Mọi con số dưới đây đi kèm tệp nguồn trong `log/` hoặc ảnh chụp trong `anh/` và ngày đo tương ứng. Không hiển thị hay đánh giá trên tập kiểm thử; không mô tả `int8` nhanh hơn `fp32`; mọi IP, tên máy và đường dẫn cá nhân trong log đã được che (`<REPO_ROOT>`, `<USER_HOME>`, `<VM_HOME>`, `<VM_IP_REDACTED>`, `<LAN_IP_REDACTED>`). Các mục chưa chạy trên production hoặc không thực hiện được ghi rõ đúng nguyên trạng (`"chưa chạy thật"` / `"không làm"`).

---

## Ưu tiên 1 (bắt buộc cho mục 6.4)

### 1.1. Xác nhận mô hình đang chạy

- **Mô hình mặc định trên trang Chẩn đoán ảnh (`#chan-doan`):** Đã chuyển từ FedAvg sang **SCAFFOLD · α = 0,1 · seed 42 · fp32** (`primaryModel()` trong [web/static/js/pages/diagnosis.js](../../web/static/js/pages/diagnosis.js)), kèm công tắc chuyển đổi trực tiếp giữa `fp32` và `int8` ngay trên thẻ kết quả chính (`#diag-primary`). Đưa lên máy chủ production ngày **`2026-11-27`** (commit `82c540f91`). Ngày `2026-11-28` deploy thêm bản sửa chữ (commit `3e592d931`): toàn web gọi validation là "tập kiểm định", và dòng giới thiệu ba trang demo ghi đúng SCAFFOLD là kết quả chính.
- **Gói mô hình đang nạp & mã băm SHA-256 (`log/prod_demo_evidence_20261127.json`, `artifacts/active_bundle.json`, `2026-11-27`):**
  - Tên gói: **`pc_v3_s42`** (`artifacts/model_bundles/pc_v3_s42/`), giao thức `mixed_pv_pd_v3_pc_r4_seed42_validation`, phạm vi `evidence_scope = validation_only`, `partition_scheme = label_alpha_0_1`, `alpha = 0,1`, `seed = 42`.
  - SHA-256 `import_manifest.json` của gói web (`artifacts/model_bundles/pc_v3_s42/import_manifest.json`): **`f40f05be7fc602de2e23b671d3284fff75e962a43861634a2406148cb62e3cbf`**.
  - SHA-256 `import_manifest.json` trong gói PC gốc (`package.import_manifest_sha256`): **`5b21a33d04fca8a05b05fca62efe07cccf100984012851a8ebb88e6e586c4b2b`**.
  - SHA-256 `scaffold` (`fp32`, `checkpoint_best.pt`): **`4817fbaceff086a64d3af79484c761743baa64b917c5e595131070944927bb05`**.
  - SHA-256 `scaffold_int8` (`torchscript_int8`, `model_dynamic_linear_torchscript.pt`): **`6e6ca73a2528726720563baad15c02982348769a89e27ab34960cde61a13a3e5`**.
  - SHA-256 `release_manifest`: `6d2c6b406b329e5016b3244c0079d1ef35103af5e73efe5b0f39c7ce1943d252`; SHA-256 `validation_manifest` (4.613 ảnh): `5094123650efd6d47e7922e0111401ad8bc60bd6b20ee39d619d4105f9bd9f6f`.
- **Danh sách mô hình đang hiển thị trên web (`GET /api/models` trên production — `log/prod_models_20261127.json`, `2026-11-27`):** Tổng cộng **`14` mục** (`count = 14`), gồm **`13` mô hình của gói `pc_v3_s42`** và **`1` mô hình tham chiếu ngoài**:
  - **9 mô hình `fp32` (`state_dict`):** `Centralized AdamW` (`centralized`), `Centralized SGD` (`centralized_sgd`), `FedAvg` (`fedavg`), `SCAFFOLD` (`scaffold`), `Local 00` (`local_00`), `Local 01` (`local_01`), `Local 02` (`local_02`), `Local 03` (`local_03`), `Local 04` (`local_04`).
  - **4 biến thể nén `int8` (`torchscript_int8`):** `Centralized AdamW int8` (`centralized_int8`), `Centralized SGD int8` (`centralized_sgd_int8`), `FedAvg int8` (`fedavg_int8`), `SCAFFOLD int8` (`scaffold_int8`).
  - **1 mô hình tham chiếu ngoài (`reference`):** `PlantVillage TorchScript (tham chiếu)` (`plantvillage_traced_reference`, tách riêng ở tab *PlantVillage*, không gộp vào bảng 13 mô hình của đồ án).
  - **Lý do 3/16 mô hình trong gói giao (`FedProx`, `MOON`, `SCAFFOLD-BN`) không hiển thị trên web:** ba mô hình này chưa được nhập qua `scripts/import_pc_package.py` và chưa chạy quy trình đối chiếu độc lập 4.613 ảnh kiểm định (`KIEM_LAI_VALIDATION`); cổng hiển thị chỉ cho phép các mô hình đã kiểm hash và đã đối chiếu. Con số `"9 mô hình"` xuất hiện ở bảng so sánh/tóm tắt là số mô hình `fp32` chính (chưa tính 4 biến thể phụ `int8`).
- **Nhãn nguyên văn của bản `int8` hiển thị trên web (`anh/02_chan_doan_int8.png`, `anh/03_so_sanh_mo_hinh.png`):**
  > `int8 động, chỉ lớp Linear (classifier); các lớp conv vẫn fp32`
- **Chỉ số hiển thị trên web (đọc trực tiếp từ API production `GET /api/models` — `log/prod_models_20261127.json` và đối chiếu giao diện `anh/01_chan_doan_fp32.png`, `anh/02_chan_doan_int8.png`, tập kiểm định `4.613` ảnh gồm `4.344` PlantVillage + `269` PlantDoc, ngày `2026-11-27`):**

| Mô hình | Định dạng | Tập đánh giá | Độ chính xác tổng | Macro-F1 tổng | PlantDoc Top-1 | Macro-F1 PlantDoc | PlantVillage Top-1 | Tệp nguồn |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `SCAFFOLD` (`web_scaffold`) | `fp32` (`state_dict`) | 4.613 ảnh | **`0,9207`** (`0.9206590071536961`) | **`0,9013`** (`0.9013210378523884`) | `50,93%` (`0.50929368`) | **`0,4834`** (`0.48336814138050194`) | `94,61%` (`0.94613260`) | `log/prod_models_20261127.json` |
| `SCAFFOLD int8` (`web_scaffold_int8`) | `torchscript_int8` (từng ảnh) | 4.613 ảnh | **`0,9220`** (`0.9219596791675699`) | **`0,9035`** (`0.9034934574355697`) | `50,93%` (`0.50929368`) | **`0,4844`** (`0.4843909510382491`) | `94,75%` (`0.94751381`) | `log/prod_models_20261127.json` |

---

### 1.2. Ảnh chụp màn hình

Toàn bộ ảnh chụp được ghi nhận bằng **Chromium headless `1920 × 1080`** (`device_scale_factor = 1`, không thanh tab, không đăng nhập `/quan-tri`, không lỗi JS/console) trực tiếp từ máy chủ production `https://datn.tranngochung.id.vn` vào ngày **`2026-11-28`** (khoảng `02:28` giờ VN, tức `2026-11-27T19:28Z`), sau khi deploy bản `3e592d931` (`log/screenshots_meta_20261128.json`, `page_errors = []`).

- **Nguồn ảnh lá mẫu cho các ảnh chẩn đoán (`01`, `02`, `02b`):** lấy từ phần **train** PlantVillage (`data/dataset_sources/mixed/pv_pd_v3/manifests/train.jsonl`, không nằm trong `val`, `test`, `calibration` và không dùng Plant Pathology 2020):
  - Đường dẫn tương đối: `PlantVillage-Dataset/raw/color/Tomato___Bacterial_spot/ae7425b4-aaae-44e0-ae8e-19623a66ed70___GCREC_Bact.Sp 2958.JPG`
  - SHA-256 ảnh mẫu: `00022e991956630b8ae95e7575bda7a96e54b72615378f733db723e7103d4785` (`log/sample_pv_train_20261127.json`).
  - Ảnh này thuộc tập huấn luyện nên mô hình đã từng học nó. Ảnh chụp chỉ minh họa giao diện, không phải phép đánh giá; số đánh giá là các chỉ số trên tập kiểm định ở Mục 1.1.

| Tệp ảnh (`anh/`) | Ngày chụp | Trang | Mô hình / Trạng thái đang chọn | Nguồn ảnh lá mẫu |
|---|---|---|---|---|
| `anh/01_chan_doan_fp32.png` | `2026-11-28` | `/#chan-doan` | **SCAFFOLD · α = 0,1 · seed 42 · fp32** (dự đoán `Tomato — Bacterial spot`, `58,3%`, cờ `không chắc`, hiện đủ 3 số tổng `0,9207 · 0,9013 · PD 0,4834`) | Ảnh train PlantVillage (`Tomato___Bacterial_spot`, sha `00022e99…`) |
| `anh/02_chan_doan_int8.png` | `2026-11-28` | `/#chan-doan` | **SCAFFOLD · α = 0,1 · seed 42 · int8** (`57,8%`, nhãn nguyên văn `"int8 động, chỉ lớp Linear (classifier); các lớp conv vẫn fp32"`, số tổng `0,9220 · 0,9035 · PD 0,4844`) | Cùng ảnh train PlantVillage |
| `anh/02b_mo_hinh_ngoai_plantvillage.png` | `2026-11-28` | `/#chan-doan` (tab `PlantVillage`) | **Mô hình ngoài MobileNetV2 (Hugging Face `c1861579…`)** (`99,8%`) | Cùng ảnh train PlantVillage |
| `anh/03_so_sanh_mo_hinh.png` | `2026-11-28` | `/#ket-qua` | Bảng đầy đủ **13 mô hình** trên **4.613** ảnh tập kiểm định | Không dùng ảnh |
| `anh/04_cong_dong.png` | `2026-11-28` | `/#hoc-lien-ket` | Trang **Cộng đồng tham gia** (FedAvg PC v3, `version 0`, `0 vòng đã nhận`, `"Phiên đang đóng"`) | Không dùng ảnh |
| `anh/05_do_qua_mang.png` | `2026-11-28` | `/#flower` | Trang **Đo qua mạng** (lịch sử `start_server`/`start_client` cũ đến `05/11`) | Không dùng ảnh |
| `anh/06_pham_vi_bang_chung.png` | `2026-11-28` | `/#phu-luc` | **Phụ lục A & B** (phạm vi `validation_only`, checksum manifest, nguồn số CPU) | Không dùng ảnh |
| `anh/00_so_do_thanh_phan.svg` | `2026-11-27` | Tài liệu kiến trúc (`2.1`) | Sơ đồ thành phần SVG: Trình duyệt → FastAPI → `model_service.py` → Bundle/SQLite | Không dùng ảnh |

---

### 1.3. Kiểm thử và cổng hiển thị

- **Kết quả chạy bộ kiểm thử tự động mới nhất (`2026-11-28`, `02:30:38 → 02:39:37` giờ VN, commit `3e592d931`):**
  - Lệnh: **`OMP_NUM_THREADS=1 python scripts/update_status.py --full-gates`**, chạy `120` tệp test. Log ở `log/full_gates_20261128.log` và `log/final_acceptance_20261128.json`.
  - Trạng thái: **`technical_acceptance = fail`, do `1` bài lỗi**:
    - `pre_demo_check`: `pass` (`0` lỗi, `4` cảnh báo về dữ liệu PlantVillage và nguồn gốc ngoài repo, đúng như dự kiến)
    - `core_tests`: `32 passed`; `scientific_guard_tests`: `18 passed`; `network_tests`: `17 passed`
    - `other_tests`: **`856 passed`, `1 failed`, `43 skipped`**
    - Tổng: **`923 passed`, `1 failed`, `43 skipped`**
  - Bài lỗi là `tests/test_server_measured_metrics.py::test_server_driven_measurement_is_timed_by_the_server_and_client_sends_no_numbers`, một bài đo thời gian mạng của trang Đo qua mạng cũ, không liên quan phần vừa sửa. Chạy riêng tệp này `3` lần liên tiếp đều đạt `7/7`, nên nhiều khả năng bài này chập chờn khi cả bộ chạy cùng lúc trên laptop thiếu RAM.
  - Lần chạy lại toàn bộ để xác nhận bị dừng giữa chừng vì máy hết RAM, nên **chưa có lần chạy đủ bộ đạt 100% trên commit `3e592d931`**.
  - Lần chạy đủ bộ gần nhất trước đó (`2026-11-27`, `18:39 → 18:48`, commit `82c540f91` cùng tài liệu): `924 passed`, `43 skipped`, `0 failed`, `technical_acceptance = pass` (`log/full_gates_20261127.log`, `log/final_acceptance_20261127.json`). Hai lần chạy khác nhau ở phần sửa chữ trên web và ở `flower_deploy/`; các test của hai phần này đều đạt trong lần chạy ngày `2026-11-28`.
- **Cổng hiển thị mô hình (`scripts/build_registry.py`, `log/build_registry_20261127.log`, `log/registry_gate_20261127.json`):**
  - Tổng cộng `24` mô hình trong `artifacts/registry.json`, trong đó **`14` mô hình đạt `web_visible = true`** (`13/13` `published_demo` của gói `pc_v3_s42` + `1/1` `plantvillage_traced_reference`), **`10` mô hình bị ẩn có lý do** (`3` historical/canonical, `4` technical_demo Flower mạng, `3` smoke cách ly).
  - Tất cả `13/13` mô hình gói web đều có `checkpoint_status = "hash_verified"`, kiểm tra khớp thứ tự `38` lớp, khai báo `preprocessing_id = "canonical_v1"`, gắn `dataset_id`/`protocol_id`, `inference_test = "pass"` trên ảnh mẫu, và `web_gate_failures = []`.
- **Xác nhận tiền xử lý `canonical_v1`:**
  - Giải mã ảnh chuẩn hóa trong `src/common/image_io.py` (`to_rgb`, dòng `12–31`): xoay thẳng theo EXIF (`ImageOps.exif_transpose`), ghép kênh trong suốt (`RGBA`/`LA`/`P`) lên nền đen `(0, 0, 0)`, rồi chuyển về `RGB`.
  - Biến đổi tensor suy luận trong `web/demo_evidence.py` (`_input_tensor`, dòng `359–371`): `Resize((224, 224), BILINEAR, antialias=True)`, `ToTensor()`, chuẩn hóa `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`, không có tăng cường dữ liệu.
  - Khớp với tệp hợp đồng đã ghim byte `artifacts/model_bundles/pc_v3_s42/contract/transforms.py` (SHA-256: **`4693c538310f95402caf55584781b1f31f7adaf25e673d05450f889ee021048f`**).
- **Cảnh báo ảnh ngoài miền / không phải lá:**
  - **Không có** mô hình hay bộ phân loại OOD (ngoài miền / không phải lá) riêng biệt.
  - Web chỉ gắn cờ **`is_uncertain`** (`web/demo_evidence.py:440`) khi xác suất lớp cao nhất `< 0,50`, hiệu xác suất top-1 trừ top-2 `< 0,20`, hoặc tổng xác suất trong loài cây đã lọc `crop_mass < 0,50` (hiện nhãn **`"không chắc"`**, xem trong `anh/01_chan_doan_fp32.png`), đồng thời hiển thị dòng lưu ý chung trên giao diện *"Cây hoặc bệnh ngoài danh mục vẫn bị xếp vào nhóm gần nhất, nên kết quả không còn ý nghĩa"*.

---

## Ưu tiên 2 (mô tả hệ thống cho Chương 6)

### 2.1. Kiến trúc

- **Ngăn xếp công nghệ & phiên bản thực tế (`log/licenses_vm_20261127.json`, `log/licenses_venv_20261127.json`, `web/static/vendor/README.md`, `2026-11-27`):**

| Tầng | Thành phần / Thư viện | Phiên bản trên VM (Production) | Phiên bản trên máy dev (`.venv`) | Vai trò |
|---|---|---|---|---|
| Giao diện (Frontend) | HTML5 + CSS3 + ES Modules (vanilla JS, không build step) | Đọc trực tiếp từ đĩa | Đọc trực tiếp từ đĩa | Báo cáo 5 chương, Demo 1–3, Phụ lục, `/quan-tri` |
| Biểu đồ UI | Chart.js (self-hosted UMD) | `4.4.1` | `4.4.1` | Biểu đồ đối chứng, phân bố non-IID, độ trễ & delta norm |
| Suy luận trong trình duyệt | `onnxruntime-web` (WASM, 1 luồng) | `1.20.1` | `1.20.1` | Trích đặc trưng 1024-d trong Web Worker trang Cộng đồng |
| Máy chủ Web & API | Python / FastAPI / Uvicorn | Python `3.11.17` · FastAPI `0.138.2` · Uvicorn `0.49.0` | Python `3.11.9` · FastAPI `0.138.2` · Uvicorn `0.49.0` | REST API, phục vụ static, rate-limit, auth admin |
| Suy luận mô hình (Server) | PyTorch CPU / TorchVision | `torch 2.14.1+cpu` · `torchvision 0.29.1+cpu` (engine `x86`) | `torch 2.14.0+cpu` · `torchvision 0.29.0` (engine `onednn`) | Nạp checkpoint `state_dict` (`fp32`), TorchScript `int8` & Grad-CAM |
| Xuất ONNX & tính toán | ONNX / ONNX Runtime / NumPy / SciPy / Scikit-learn | `onnx 1.23.2` · `onnxruntime 1.31.0` · `numpy 2.4.6` · `scipy 1.17.1` · `scikit-learn 1.9.1` | `onnx 1.23.2` · `onnxruntime 1.31.0` · `numpy 2.4.6` · `scipy 1.17.1` · `scikit-learn 1.9.1` | Kiểm SHA, xuất/chạy ONNX cộng đồng, tính macro-F1 |
| Học liên kết mạng | Flower (`flwr`) + gRPC (`grpcio`) | `flwr 1.39.0` | `flwr 1.36.0` | Trang `#flower` cũ & gói độc lập `flower_deploy/` (`SuperLink`/`SuperNode`) |
| Lưu trữ Cộng đồng | SQLite (WAL) + `.npz` heads | SQLite tích hợp Python 3.11 | SQLite tích hợp Python 3.11 | Lưu vòng, mã tham gia HMAC, cập nhật, các phiên bản head |

- **Sơ đồ thành phần:** xem tệp vector **`anh/00_so_do_thanh_phan.svg`** (và bản Mermaid nguồn trong `docs/ARCHITECTURE.md` mục 5).
  - Luồng một yêu cầu dự đoán ảnh:
    1. Trình duyệt gửi ảnh (≤ 10 MB, JPG/PNG/WEBP) qua `POST /api/inference/all` (`web/routers/inference.py`).
    2. API kiểm magic bytes và giới hạn độ phân giải (≤ 40 triệu điểm ảnh), gọi `model_service` (một cửa duy nhất).
    3. `web/services/model_service.py` kiểm `web_visible == true` từ `artifacts/registry.json`, lọc theo danh sách lớp nếu người dùng chọn cây (`crop`).
    4. `web/demo_evidence.py` nạp mô hình từ `artifacts/model_bundles/pc_v3_s42/` (kiểm SHA-256 trước khi nạp), chuyển ảnh qua `to_rgb()` và `_input_tensor()` (`canonical_v1`), chạy inference (`fp32` `state_dict` hoặc TorchScript `int8`) và Grad-CAM (chỉ `fp32`), trả JSON kèm `metrics_summary` và cờ `is_uncertain`.

- **Danh sách API chính (`web/app.py` và `web/routers/*`):**

| Nhóm | Phương thức & Đường dẫn | Đầu vào chính | Đầu ra / Mục đích |
|---|---|---|---|
| Trang web | `GET /`, `GET /quan-tri` | Không | Trang báo cáo/demo (`index.html`), trang quản trị (`admin/admin.html`) với CSP |
| Mô hình & Bằng chứng | `GET /api/models`, `GET /api/demo/evidence`, `GET /api/compare`, `GET /api/evidence/{summary,verification,details,partitions}` | Query tùy chọn `protocol_id` | Danh sách `14` mô hình `web_visible`, `alpha`/`seed`/`format`, SHA-256, số liệu validation `4.613` ảnh |
| Suy luận ảnh | `POST /api/inference/all` | `multipart/form-data`: `file`, query `true_class`, `explain`, `crop` | Dự đoán cả `13` mô hình gói web, xác suất, cờ `is_uncertain`, Grad-CAM (`fp32`) |
| Suy luận tham chiếu & đôi | `POST /api/inference/plantvillage`, `POST /api/inference` | `multipart/form-data`: `file`, `federated_source`, `true_class` | Dự đoán mô hình ngoài Hugging Face / cặp baseline |
| Giám sát hệ thống | `GET /api/status`, `GET /api/metrics/{mode}`, `GET /api/clients`, `GET /api/weights/inspect`, `GET /api/artifacts/status` | Query `alpha`, `layer`, `federated_source` | Trạng thái máy chủ, CPU, giới hạn train, phân bố non-IID client, trọng số |
| Cộng đồng (Công khai) | `GET /api/community/status`, `POST /api/community/join`, `GET /api/community/feature-model`, `GET /api/community/round`, `POST /api/community/update`, `GET /api/community/history`, `GET /api/community/heads/{version}`, `POST /api/community/predict` | Code JSON, token HMAC, payload update (`~208 KB` b64), hoặc ảnh predict | Trạng thái vòng `version`, tệp `feature_model.onnx`, cập nhật head `155.800 B`, lịch sử & dự đoán |
| Flower qua mạng | `GET /api/flower/{live,runs,detail,health,agents}`, `POST /api/flower/agents/heartbeat`, `GET /api/flower/client-package/{status,install.bat,file}` | `run`, `round`, `item` | Lịch sử các vòng đo mạng, chi tiết băm từng client, tình trạng máy đã cài |
| Quản trị / Huấn luyện | `/api/community/admin/*`, `POST /api/centralized/train`, `POST /api/federated/train`, `POST /api/train/stop`, `POST /api/flower/demo/{start,stop}` | Token quản trị (`Basic` hoặc `Bearer`, trả `401` nếu thiếu) | Mở/đóng phiên cộng đồng, phát/thu hồi mã, rollback head, chạy smoke/Flower demo |

- **Cách chạy & nạp gói mới:** xem chi tiết tại **`README.md` (Mục 1 & 2)** — tóm tắt: Python `3.11`, `pip install -r requirements.txt`, `git lfs pull`, nạp gói PC bằng `scripts/import_pc_package.py` + `scripts/swap_web_models.py --name pc_v3_s42 --validation-only`, khởi động bằng `python -m uvicorn web.app:app --host 0.0.0.0 --port 8088`.
- **Kho mã nguồn & triển khai công khai:**
  - Repository: `https://github.com/khanh51024/Federated-Learning-DoAn-TotNghiep.git`
  - Nhánh: **`feat/int8-torchscript-pc-v3`**
  - Commit đang chạy trên máy chủ web (VM): **`3e592d931`** (`fix(web,flower): goi validation la 'tap kiem dinh'...`) tại `/home/ubuntu/fl-demo-20261128-chu`, deploy ngày `2026-11-28`; bản trước là `82c540f91` (`fl-demo-20261128-scaffold`). Nhật ký triển khai ở `docs/SERVER_DEPLOY_20261005.md`. Các commit sau `3e592d931` chỉ đổi tài liệu, báo cáo và log.
  - Địa chỉ công khai: **`https://datn.tranngochung.id.vn`** (chạy thật trên VM Linux Ubuntu sau nginx reverse proxy → `127.0.0.1:8088`, `systemd` unit `cropfed-demo.service`, `ActiveState = active`, `NRestarts = 0`).

---

### 2.2. Trang "Cộng đồng tham gia" (học liên kết lớp cuối trong trình duyệt, 38.950 tham số)

- **Phần trích đặc trưng & lớp huấn luyện:**
  - Đóng băng backbone MobileNetV3-Small và hai lớp `classifier[0..2]` của **FedAvg PC v3** (SHA-256 checkpoint gốc: `5f923b6d5b1eabc6517880c92e67af7346c04187b9790f64f97124d7a1ce4723`), xuất ra `feature_model.onnx` (`6.080.646` byte, SHA-256 `a4a57efb…`).
  - Việc trích vector đặc trưng `1024` chiều chạy **hoàn toàn ở trình duyệt** trong Web Worker (`web/static/js/workers/community-worker.js`) bằng **`onnxruntime-web 1.20.1`** (`wasm`, `numThreads = 1`).
  - Xác nhận **`38.950` tham số:** lớp phân loại cuối `classifier.3` biến đổi `1024 → 38` lớp có ma trận trọng số `38 × 1024 = 38.912` phần tử + `38` bias = **`38.950` tham số** (`155.800` byte `float32`, xác nhận tại `src/federated/community.py:34` và `docs/COMMUNITY_FL.md:13`).
- **Thuật toán tổng hợp & huấn luyện cục bộ:**
  - Trình duyệt huấn luyện softmax regression thuần JS trong Worker (`trainSoftmax`, `community-math.js`) với chính sách mặc định từ máy chủ (`log/community_vm_state_20261127.json`): **`local_epochs = 3`**, `local_lr = 0,01`, `local_batch = 16`, giữ lại `holdout_fraction = 0,2` (20% ảnh cục bộ để chấm trước/sau).
  - Máy chủ tổng hợp theo thuật toán **FedAvg** (`aggregate_fedavg` trong `src/federated/community.py`), trọng số tỉ lệ theo số ảnh hợp lệ `min(num_examples, n_cap)`.
- **Ảnh của người dùng & dữ liệu đi qua mạng:** Ảnh **không rời khỏi trình duyệt**. Không có yêu cầu `multipart` hay byte ảnh nào được gửi lên máy chủ; client chỉ gửi JSON chứa `head` (38.950 tham số `float32` mã hóa base64), `round_id`, `parent_sha`, `num_examples`, phân bố nhãn `label_counts[38]` và thông số đo cục bộ.
- **Kiểm cập nhật xấu & giới hạn (`src/federated/community.py`, `docs/COMMUNITY_FL.md`):**
  - Kiểm độ dài nhị phân giải mã đúng **`155.800` byte**, kiểm hữu hạn (`NaN`/`Inf` bị loại), kiểm khớp `parent_sha`, mỗi mã tham gia chỉ gửi 1 cập nhật mỗi vòng, yêu cầu tối thiểu `n_min = 5` ảnh, trần trọng số FedAvg `n_cap = 200`, tổng `label_counts == num_examples`.
  - Cắt chuẩn L2 của `delta = head_new - head_parent` tại **`clip_norm = 1,0`**; từ chối cập nhật không thay đổi (`no_change`), giới hạn thân POST `≤ 320 KB` (`nginx ≤ 1 MB`), giới hạn tần suất (rate-limit), và **cổng không-thoái-lui** đánh giá trên `eval_features.npz` (`4.613` mẫu, ngưỡng tụt tối đa `epsilon = 0,005`).
- **Số đo byte thật từ log (`scripts/e2e_community.py`, `log/e2e_community_20261127.log`, `2026-11-27`):**
  - Chạy kịch bản kiểm thử đầu-cuối cục bộ bằng Chromium + Worker thật (3 trình duyệt tham gia vòng 1 + 1 client đầu độc qua API vòng 2): **`52/52` kiểm tra đạt**.
  - `POST` lớn nhất đo được trên mạng cho một lần gửi cập nhật: **`208.168` byte** (tương ứng `155.800` byte `float32` sau mã hóa base64 + JSON metadata; `0` yêu cầu tải ảnh lên). Client đầu độc (chuẩn delta `385,5212`) bị cắt về `1,0` đúng thiết kế.
- **Trạng thái chạy thật trên production (`log/community_vm_state_20261127.json`, `log/prod_community_status_20261127.json`, kiểm tra chỉ-đọc `/var/lib/cropfed-community/community.sqlite3` ngày `2026-11-27`):**
  - `current_version = "0"`, `open = "0"` (*Phiên đang đóng*), `rounds = 0`, `codes = 0`, `participants = 0`, `updates = 0`, `events = 0`; chỉ có `heads/v000000.npz` (`156.306` byte, head khởi đầu của FedAvg PC v3).
  - Kết luận thực tế trên production: **chưa chạy thật** (số đo byte ở trên lấy từ chạy thử cục bộ `e2e_community.py`, không phải số phiên người dùng thật trên production).

---

### 2.3. Trang "Đo qua mạng" và demo học liên kết qua mạng thật (`N4.4`; Flower độc lập)

- **Trang `#flower` đo gì & thực trạng các lượt cũ (`log/prod_flower_runs_20261127.json`):**
  - Trang `#flower` hiện hiển thị RTT giữa client và máy chủ, thời gian huấn luyện cục bộ, thời gian vòng, dung lượng gửi/nhận, mã băm kiểm từng chiều và tình trạng máy cài agent.
  - Các lượt đo lịch sử hiện có trên trang (`2026-11-03` đến `2026-11-05`) chạy bằng `flwr.server.start_server` / `flwr.client.start_client` cũ (chỉ FedAvg), **không** dùng `flower-superlink`/`flower-supernode` (Flower 1.36+ App/SuperLink/SuperNode) và không chạy FedProx.
- **Triển khai gói Flower độc lập mới (`flower_deploy/`, hoàn thiện mã ngày `2026-11-27`):**
  - Cấu trúc: `flower_deploy/pyproject.toml` (`[tool.flwr.app]`, `serverapp = "flower_deploy.server_app:app"`, `clientapp = "flower_deploy.client_app:app"`), dùng `flwr 1.36.0` chế độ **`flower-superlink` + `flower-supernode` + `flwr run --insecure`** (cờ `--insecure` cho mạng LAN nội bộ không bật TLS).
  - Mô hình & vòng học: tái sử dụng `MobileNetV3-Small` và vòng học `src/federated/client_app.py` / `src/centralized/train.py`; hỗ trợ mặc định **FedAvg** và bật **FedProx** qua `--run-config "num-server-rounds=5 proximal-mu=0.01"` (thêm số hạng $\frac{\mu}{2}\|w - w_g\|^2$).
  - Dữ liệu: `scripts/make_mini_partition.py` tạo phân hoạch Dirichlet non-IID `α = 0,1` cho client `0` (`119` ảnh) và client `1` (`139` ảnh) **chỉ từ tập `train`**; server đánh giá độc lập trên **`global_val.csv` (`114` ảnh `val`)**, tuyệt đối không dùng `test`.
  - Script đóng gói & chạy trên 2 laptop qua Wi-Fi/LAN: `CHAY_FLOWER_DOC_LAP_MAY1.bat`, `CHAY_FLOWER_DOC_LAP_MAY2.bat`, `scripts/build_flower_deploy_package.py`. Gói zip cho Máy 2 chạy được mà không cần cài môi trường: `tmp/flower_deploy_laptop2.zip` (dựng lại ngày `2026-11-28` theo commit `3e592d931`, `260.368.021` byte, SHA-256 `184ad181…`, gồm `199` tệp mã/dữ liệu riêng của `client_01` và `25.704` tệp Python 3.11 / `flwr 1.36.0` / `torch` portable).
  - **Sửa ngày `2026-11-28` (commit `3e592d931`):**
    - Mô hình khởi đầu lấy trọng số ImageNet (`pretrained-init = true`, máy chủ gửi xuống mọi client), mỗi vòng học `local_epochs = 2`.
    - Log client có thêm `machine_id` (8 ký tự đầu SHA-256 của tên máy, không ghi tên máy). Log máy chủ có thêm `init` và `server_machine_id`.
  - **Lệnh chạy** (Máy 1 tự tạo cấu hình kết nối `local-deployment` trong `tmp/flwr_home/config.toml`):
    - Máy 1: `CHAY_FLOWER_DOC_LAP_MAY1.bat fedavg 5` (hoặc `fedprox 5`). Tệp này chạy `flower-superlink --insecure --isolation subprocess --fleet-api-address 0.0.0.0:9092 --control-api-address 0.0.0.0:9093`, rồi `flower-supernode --insecure --superlink 127.0.0.1:9092 --node-config "client-id=0 partition-dir='tmp/flower_mini/partition' ..."`, rồi `flwr run flower_deploy local-deployment --stream --run-config "num-server-rounds=5 local-epochs=2 proximal-mu=<0 | 0.01> seed=42 pretrained-init=true"`.
    - Máy 2: `CHAY_FLOWER_DOC_LAP_MAY2.bat <IP Máy 1>`, tệp này chạy `flower-supernode --insecure --superlink <IP>:9092 --node-config "client-id=1 ..."`.
- **Thử mã sau khi sửa, trên 1 máy (KHÔNG TÍNH LÀM BẰNG CHỨNG N4.4; `log/local_superlink_1pc_imagenet/`, `run_id = 15125945424859509309`, `2026-11-27T19:19–19:22Z`):**
  - Chạy `flower-superlink` cùng 2 `flower-supernode` trên laptop 1: FedAvg 5 vòng, khởi tạo ImageNet, `local_epochs = 2`, `119` + `139` ảnh train, đánh giá trên `114` ảnh val. Cả hai client có cùng `machine_id = 49e644e6` vì chạy chung một máy.
  - Độ chính xác trên tập kiểm định mini qua các vòng 0→5: `0,0175 → 0,1228 → 0,2719 → 0,3070 → 0,3772 → 0,4211` (macro-F1 `0,0121 → 0,3499`, loss `3,7285 → 2,5925`). Mỗi vòng khoảng `26–29 s`; mỗi chiều mỗi client truyền `6.275.944` byte.
  - Kết luận: sau khi sửa, mô hình đã học được. Đây chỉ là bước thử mã trên một máy, số đo hai máy thật là Lượt B bên dưới.
- **Lượt B: chạy thật trên 2 laptop qua Wi-Fi/LAN, khởi tạo ImageNet (`N4.4`; `log/flower_2laptop_lan_imagenet/`; `2026-11-28` lúc `16:22–16:48` giờ VN, tức `09:22–09:48Z`; mã `flower_deploy/` ở commit `3e592d931`, Máy 2 đối chiếu MD5 khớp 4 tệp):**
  - **Thiết lập:**
    - `flwr 1.36.0`, `flower-superlink` + 2 `flower-supernode`, `--insecure` trên mạng LAN nội bộ.
    - Máy 1 (laptop) chạy SuperLink, ServerApp và SuperNode client `0`: `machine_id = 49e644e6`, `node_id = 2028520568854337952`, `119` ảnh train.
    - Máy 2 (laptop khác, cùng mạng Wi-Fi) chạy SuperNode client `1`: `machine_id = 73df948a`, `node_id = 18004479230938433461`, `139` ảnh train.
    - Mỗi client chỉ có thư mục ảnh của chính nó. Máy chủ đánh giá trên `global_val.csv` (`114` ảnh val, không dùng ảnh test).
    - `local_epochs = 2`, `seed = 42`, khởi tạo ImageNet do máy chủ gửi xuống.
  - **Lệnh:**
    - Máy 1: `flower-superlink --insecure --isolation subprocess --fleet-api-address 0.0.0.0:9092 --control-api-address 127.0.0.1:9093`, `flower-supernode --insecure --superlink 127.0.0.1:9092 --node-config "client-id=0 ..."` và `flwr run flower_deploy local-deployment --stream --run-config "num-server-rounds=5 local-epochs=2 proximal-mu=<0.0 | 0.01> seed=42 pretrained-init=true"`.
    - Máy 2: `CHAY_FLOWER_DOC_LAP_MAY2.bat <IP Máy 1>`.
  - **Kết quả theo vòng** (nguồn `server_run_*.jsonl`, bảng gộp `TOM_TAT_TUNG_VONG.csv`):

| Lượt | `run_id` | Vòng | Độ chính xác val (114 ảnh) | Macro-F1 | Thời gian vòng (s) | Học cục bộ C0 / C1 (s) |
|---|---|---:|---:|---:|---:|---|
| FedAvg | `6980154151150636061` | 0 | `0,0175` | `0,0121` | — | — |
| | | 1 | `0,1228` | `0,0911` | `131,0` | `4,5` / `52,6` |
| | | 2 | `0,2719` | `0,2078` | `172,4` | `4,4` / `50,9` |
| | | 3 | `0,3070` | `0,2489` | `177,0` | `4,3` / `54,8` |
| | | 4 | `0,3684` | `0,2953` | `232,3` | `4,3` / `62,3` |
| | | 5 | **`0,4211`** | `0,3489` | `188,6` | `5,0` / `56,7` |
| FedProx μ = 0,01 | `8056128824731629896` | 0 | `0,0175` | `0,0121` | — | — |
| | | 1 | `0,1228` | `0,0911` | `88,8` | `4,6` / `53,2` |
| | | 2 | `0,2719` | `0,2071` | `91,2` | `4,6` / `52,4` |
| | | 3 | `0,3070` | `0,2500` | `96,7` | `4,5` / `54,8` |
| | | 4 | `0,3684` | `0,2953` | `118,1` | `4,5` / `65,1` |
| | | 5 | **`0,4211`** | `0,3492` | `91,0` | `4,2` / `53,6` |

  - **Đối chiếu log:**
    - Mỗi vòng ở cả hai lượt đều nhận đủ `2/2` phản hồi.
    - Mỗi chiều mỗi client truyền `6.275.944` byte tensor, tổng `12.551.888` byte mỗi chiều mỗi vòng.
    - Ở mọi vòng, `recv_hash` của cả hai client bằng `model_hash` máy chủ ghi ở vòng trước.
    - Số ảnh máy chủ ghi cho từng `node_id` khớp với log riêng của client.
    - Giờ trong log client luôn đứng trước giờ máy chủ ghi kết thúc vòng.
    - Không có lỗi hay mất kết nối.
  - **Ghi chú:**
    - Số này chỉ minh họa hệ thống (258 ảnh học, 114 ảnh đánh giá, 5 vòng), không so với các bảng kết quả chính.
    - Với `μ = 0,01`, 2 epoch và 5 vòng, FedProx cho cùng độ chính xác như FedAvg; macro-F1 chỉ khác ở chữ số thứ ba (`0,3492` so với `0,3489`). Không kết luận thuật toán nào tốt hơn.
    - Thời gian vòng của lượt FedAvg dài hơn FedProx vì lúc đó có thêm một lượt FedAvg trùng chạy song song: lệnh `flwr run` bị gửi hai lần (`run_id = 6986511768339723488`, `09:22–09:38Z`). Lượt trùng này cho kết quả giống hệt từng vòng (`0,0175 → 0,4211`), log cũng nằm trong cùng thư mục và có thể xem là bằng chứng chạy lặp lại cho cùng kết quả.
    - Máy 2 học `139` ảnh mất khoảng `51–88 s` mỗi vòng, Máy 1 học `119` ảnh mất khoảng `4–7 s`, nên thời gian mỗi vòng chủ yếu là chờ Máy 2.
- **Kết quả kiểm thử kỹ thuật trên 1 máy, bản đầu (CHỈ ĐỂ THỬ MÃ, KHÔNG TÍNH LÀM BẰNG CHỨNG N4.4 — `log/local_superlink_1pc_test/`, `2026-11-27`):**
  - Chạy `flower-superlink` + 2 `flower-supernode` trên cùng laptop 1 (`flwr 1.36.0`), 1 vòng FedAvg + 1 vòng FedProx (`proximal_mu = 0,01`), `local_epochs = 1`, dữ liệu thật (`119` + `139` ảnh train, đánh giá trên `114` ảnh val):
    - **Dung lượng truyền nhận đo từ log:** **`6.275.944` byte tensor mỗi chiều / mỗi client / mỗi vòng** (khớp chính xác mức lý thuyết 6,28 MB của MobileNetV3-Small `fp32`), kích thước đóng gói `.npy` trên dây truyền `6.307.176` byte; tổng 2 client một vòng `bytes_down_total = 12.551.888`, `bytes_up_total = 12.551.888`.
    - Chuỗi `recv_hash` / `send_hash` / `model_hash` khớp 100%, không lỗi gRPC; vòng FedAvg cho `model_hash = f134fd04…`, vòng FedProx (`μ = 0,01`) cho `model_hash = 8464e737…`.
- **Lượt A: chạy thật trên 2 laptop qua Wi-Fi/LAN, mô hình khởi tạo ngẫu nhiên (`N4.4`; `log/flower_2laptop_lan/`; `2026-11-28` lúc `00:04–00:16` giờ VN, tức `2026-11-27T17:04–17:16Z`; mã `flower_deploy/` ở commit `d1f12d604`):**
  - Thiết lập thực tế: `flwr 1.36.0`, `--insecure` qua Wi-Fi/LAN nội bộ; Máy 1 chạy `flower-superlink` (`0.0.0.0:9092–9093`) + `flower-supernode` Client `0` (`node_id = 908643358819995862`, `119` ảnh train); Máy 2 chạy từ gói portable `tmp/flower_deploy_laptop2.zip` kết nối tới Máy 1 với `flower-supernode` Client `1` (`node_id = 16554911047556334060`, `139` ảnh train). Đánh giá phía server trên `global_val.csv` (`114` ảnh `val`, `val_data_mode = "real"`, `0` ảnh test), `local_epochs = 1`, `seed = 42`.
  - **Lượt 1 — FedAvg 5 vòng (`proximal_mu = 0,0`, `run_id = 13304694897496769632`, tổng `349,30 s`, nguồn `server_run_13304694897496769632.jsonl`, `client_00_run_13304694897496769632.jsonl` & `client_01_run_13304694897496769632.jsonl`):**
    - Tất cả `5/5` vòng nhận đủ `2/2` phản hồi từ cả `node_id` Máy 1 (`client_id = 0`, `119` ảnh) và `node_id` Máy 2 (`client_id = 1`, `139` ảnh), tổng `258` ảnh/vòng, `0` lỗi; mỗi client truyền nhận đúng **`6.275.944` byte tensor/chiều/vòng** (`bytes_down_total = 12.551.888`, `bytes_up_total = 12.551.888`; kích thước `.npy` trên dây gRPC `6.307.176` byte/chiều/node). Chuỗi `recv_hash` của cả Client `0` lẫn Client `1` ở vòng `r` khớp 100% với `model_hash` vòng `r-1` của server.

| Vòng | Thời gian vòng (`round_duration_s`) | Train C0 / C1 (`s`) | `update_norm` C0 / C1 | `val_accuracy` (`114` ảnh) | `val_macro_f1` | `val_loss` | SHA-256 `model_hash` |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0` | `0,0` | — | — | `0,0263` | `0,0014` | `3,6376` | `9cd8740f…` |
| `1` | `78,516` (`fit 77,314`) | `6,301` / `35,077` | `2,3466` / `2,9161` | `0,0263` | `0,0013` | `3,6376` | `b323330c…` |
| `2` | `66,606` (`fit 65,359`) | `5,730` / `28,473` | `2,2420` / `2,7860` | `0,0263` | `0,0013` | `3,6376` | `47eb6300…` |
| `3` | `69,496` (`fit 68,271`) | `5,793` / `30,640` | `2,1425` / `2,6619` | `0,0263` | `0,0013` | `3,6376` | `82f03852…` |
| `4` | `66,111` (`fit 64,905`) | `6,090` / `28,107` | `2,0475` / `2,5437` | `0,0263` | `0,0013` | `3,6376` | `65437de4…` |
| `5` | `68,531` (`fit 67,308`) | `6,118` / `29,848` | `1,9574` / `2,4310` | `0,0263` | `0,0013` | `3,6376` | `4a4cee0c…` |

  - **Lượt 2 — FedProx 5 vòng (`proximal_mu = 0,01`, `run_id = 18246569550256757196`, tổng `346,37 s`, nguồn `server_run_18246569550256757196.jsonl`, `client_00_run_18246569550256757196.jsonl` & `client_01_run_18246569550256757196.jsonl`):**
    - Tất cả `5/5` vòng nhận đủ `2/2` phản hồi (`119 + 139 = 258` ảnh, `0` lỗi), dung lượng truyền nhận giữ nguyên **`6.275.944` byte tensor/chiều/client/vòng** (`12.551.888` B tổng/chiều), `recv_hash` trên cả 2 máy khớp 100% `model_hash` vòng trước. So với FedAvg, số hạng điều chuẩn gần $\frac{\mu}{2}\|w - w_g\|^2$ làm `send_hash` của cả C0, C1 và `model_hash` phân kỳ ngay từ vòng 1 (`e0c67f90…` khác `b323330c…`; `send_hash` C1 vòng 1 `27913aa9…` khác `3496bd2d…`).

| Vòng | Thời gian vòng (`round_duration_s`) | Train C0 / C1 (`s`) | `update_norm` C0 / C1 | `val_accuracy` (`114` ảnh) | `val_macro_f1` | `val_loss` | SHA-256 `model_hash` |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0` | `0,0` | — | — | `0,0263` | `0,0014` | `3,6376` | `9cd8740f…` |
| `1` | `61,038` (`fit 59,827`) | `6,130` / `28,058` | `2,3466` / `2,9161` | `0,0263` | `0,0013` | `3,6376` | `e0c67f90…` |
| `2` | `67,744` (`fit 66,524`) | `5,887` / `29,078` | `2,2420` / `2,7860` | `0,0263` | `0,0013` | `3,6376` | `7d122748…` |
| `3` | `66,337` (`fit 65,114`) | `5,842` / `29,208` | `2,1426` / `2,6619` | `0,0263` | `0,0013` | `3,6376` | `23cf0e1a…` |
| `4` | `69,082` (`fit 67,872`) | `5,822` / `31,241` | `2,0475` / `2,5437` | `0,0263` | `0,0013` | `3,6376` | `2f5049b6…` |
| `5` | `82,125` (`fit 80,916`) | `6,042` / `42,085` | `1,9573` / `2,4310` | `0,0263` | `0,0013` | `3,6376` | `d10f9d2b…` |

  - **Ghi chú về Lượt A:**
    - Lượt A chứng minh phần hệ thống: 2 máy thật, 2 `node_id` khác nhau, đủ `2/2` phản hồi trong mỗi vòng, đúng số byte, chuỗi mã băm khớp. Thời gian học cục bộ của Máy 2 (`28,1–42,1 s` cho `139` ảnh) dài hơn Máy 1 (`5,7–6,3 s` cho `119` ảnh) nhiều lần, cho thấy hai client chạy trên hai phần cứng khác nhau.
    - Lượt A **không** cho thấy mô hình học được. Mô hình khởi tạo ngẫu nhiên (`weights=None`) và chỉ học khoảng 20 bước SGD, nên đầu ra gần như đều trên 38 lớp: loss đứng ở `3,6376` (= ln 38) và độ chính xác đứng ở `0,0263` (`3/114`) suốt 5 vòng.
    - Máy chủ vẫn nạp trọng số mới mỗi vòng (`model_hash` đổi, macro-F1 đổi từ `0,0014` xuống `0,0013`), nên đây không phải lỗi ghi log.
    - Log của Lượt A chưa có `machine_id`; trường này được thêm từ commit `3e592d931`.
    - Chưa có ảnh chụp hai máy đang chạy.

---

### 2.4. Mô hình tham chiếu MobileNetV2 (Hugging Face)

- **Định danh & nguồn tham khảo:**
  - Tên repo Hugging Face: **`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`**
  - Tác giả: `linkanjarad` (fine-tune trên nền `google/mobilenet_v2_1.0_224`)
  - Snapshot commit đã ghim: **`c1861579a670fb6232258805b801cd4137cb7176`**
  - Giấy phép trên model card: **`other`** (tra cứu trực tiếp từ thẻ metadata mô hình trên Hugging Face ngày `2026-11-27`)
  - Đường dẫn: `https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`
  - Bản đóng gói cục bộ để suy luận: `artifacts/checkpoints/plantvillage_traced.pt` (TorchScript, SHA-256: `eab794cd9d9138f1e77d5dfc6166602da8a984b728c4228a23d7b84228cdf161`).
- **Tập huấn luyện, số lớp & ánh xạ:**
  - Tác giả huấn luyện trên **Kaggle "New Plant Diseases Dataset"** (bản tăng cường của PlantVillage), gồm **`38` lớp**; thứ tự `id2label 0..37` trùng với taxonomy 38 lớp của đồ án (`artifacts/report_snapshots/20261003/artifacts/plantvillage_reference_eval.json`).
  - Tiền xử lý bắt buộc của mô hình này là `hf_half_256_224` (`mean = [0,5; 0,5; 0,5]`, `std = [0,5; 0,5; 0,5]`) thay cho chuẩn hóa ImageNet.
- **Số đo của nhóm trên tập kiểm định 4.613 ảnh (`artifacts/report_snapshots/20261003/artifacts/plantvillage_reference_eval.json`, chỉ lấy phần `validation`):**
  - Xác nhận cùng tập kiểm định: `validation_manifest_sha256 = 5094123650efd6d47e7922e0111401ad8bc60bd6b20ee39d619d4105f9bd9f6f` (`4.613` ảnh = `4.344` PlantVillage + `269` PlantDoc), khớp tuyệt đối với `pc_v3_s42`.
  - Độ chính xác tổng (`validation.overall.top1_accuracy`): **`0,9159`** (`0.9158898764361587`)
  - Macro-F1 tổng (`validation.overall.macro_f1_supported`): **`0,8916`** (`0.8915604921021011`)
  - PlantDoc top-1 (`validation.by_source.plantdoc.top1_accuracy`, `269` ảnh): **`0,2379`** (`0.2379182156133829`, Macro-F1 PlantDoc `0,2979`).
  - **Cảnh báo rò rỉ dữ liệu:** tập huấn luyện của tác giả xuất phát từ chính PlantVillage nên phần đánh giá trên PlantVillage (`95,79%` trên `val`) gần như chắc chắn bị rò rỉ (`plantvillage: "likely"` — không tính làm đối chứng công bằng); phép thử trên **PlantDoc (`0,2379`)** mới là phép thử ngoài phòng khách quan vì mô hình chưa từng học trên PlantDoc.
- **Hiển thị trên web:** Web gắn nhãn rõ `"Mô hình ngoài (MobileNetV2, Hugging Face) ... làm mức tham chiếu bên ngoài"` và badge `"Tham chiếu (không phải FedAvg)"` (xem ảnh `anh/02b_mo_hinh_ngoai_plantvillage.png`).

---

### 2.5. Độ trễ suy luận trên thiết bị đích (nhận xét đợt 3)

- **Giao thức đo (`scripts/bench_int8_latency.py`, khớp chuẩn E5):**
  - Biến thể so sánh: **`SCAFFOLD fp32`** (xuất `torch.jit.trace` + `torch.jit.freeze`) và **`SCAFFOLD int8`** (`model_dynamic_linear_torchscript.pt` từ gói `pc_v3_s42`).
  - Đầu vào: batch `1`, tensor ngẫu nhiên `1 × 3 × 224 × 224` (`seed = 0`, không tính tiền xử lý ảnh).
  - Số lượt: `20` lần khởi động (warmup), `200` lần đo liên tiếp ở `1` luồng và `4` luồng.
- **Kết quả trên thiết bị đích thật — Máy chủ web Linux x86_64 (`log/latency_vm_20261127.json`, đo `2026-11-27` bằng `.venv` của dịch vụ đang chạy):**
  - Môi trường: CPU x86_64 đa nhân (12 luồng logic được cấp), `PyTorch 2.14.1+cpu`, quantization engine mặc định **`x86`** (hỗ trợ `qnnpack, onednn, x86, fbgemm`).

| Số luồng | Định dạng | Median (ms) | Mean (ms) | p90 (ms) | p95 (ms) | Nhận xét |
|---:|---|---:|---:|---:|---:|---|
| `1` | `SCAFFOLD fp32` (TorchScript freeze) | **`2,757`** | `2,760` | `2,785` | **`2,803`** | Cơ sở |
| `1` | `SCAFFOLD int8` (dynamic Linear) | **`2,686`** | `2,686` | `2,701` | **`2,709`** | Chênh `-0,072 ms`, thực tế **tương đương** |
| `4` | `SCAFFOLD fp32` (TorchScript freeze) | **`2,543`** | `2,545` | `2,561` | **`2,566`** | Cơ sở |
| `4` | `SCAFFOLD int8` (dynamic Linear) | **`2,481`** | `2,481` | `2,499` | **`2,504`** | Chênh `-0,062 ms`, thực tế **tương đương** |

- **Kết quả đối chứng trên máy phát triển — Laptop x86_64 Windows (`log/latency_dev_pc_20261127.json`, đo `2026-11-27`):**
  - Môi trường: CPU laptop x86_64 (16 luồng logic), `PyTorch 2.14.0+cpu`, quantization engine **`onednn`**.
  - 1 luồng: `fp32` median **`4,738 ms`** (p95 `5,544 ms`) vs `int8` median **`4,546 ms`** (p95 `5,489 ms`) → **tương đương**.
  - 4 luồng: `fp32` median **`5,753 ms`** (p95 `7,322 ms`) vs `int8` median **`5,906 ms`** (p95 `7,706 ms`) → **tương đương**.
  - Ghi chú: cả trên thiết bị đích (VM Linux) lẫn máy phát triển, độ trễ suy luận 1 ảnh giữa `fp32` và `int8 dynamic Linear` là **tương đương** (chênh vài phần trăm milli-giây vì lượng tử hóa động chỉ áp dụng cho các lớp `Linear` ở phần đầu phân loại, toàn bộ các lớp tích chập `conv` vẫn chạy ở `fp32`; giá trị `int8` chủ yếu giảm dung lượng tệp TorchScript khoảng `30%`, từ `6.239.798` byte (`fp32`) xuống `4.355.758` byte (`int8`), theo `INT8_E5_SUMMARY.json`). Con số tham chiếu cũ trong báo cáo (`8,21` / `8,25 ms`) đo ở đợt trước cũng cho cùng kết luận tương đương này.

- **Đo đầu-cuối (end-to-end) một yêu cầu dự đoán trên web production (`scripts/web_model_check.py`, `log/web_model_check_prod_20261127.json`, đo `2026-11-27`):**
  - Phạm vi kiểm tra: **`59` ảnh** lấy từ **`20` ảnh PlantVillage `val` + `20` ảnh PlantDoc `val` + `19` ảnh mẫu gallery**, **0 ảnh từ tập `test`**.
  - Lưu ý quan trọng: endpoint `POST /api/inference/all` của web thực hiện giải mã ảnh, xoay EXIF/ghép nền đen, biến đổi `canonical_v1` **và chạy suy luận lần lượt cả `13` mô hình** trong một HTTP request (tính tách riêng với số E5 từng mô hình ở trên):
    - Thời gian xử lý phía máy chủ (`timing_ms.predict_median` / `predict_p95`, cho cả `13` mô hình): **`167,5 ms`** / **`253,3 ms`**.
    - Thời gian khứ hồi HTTPS qua mạng từ client (`timing_ms.round_trip_median` / `round_trip_p95`): **`448 ms`** / **`688 ms`**.
    - Độ nhất quán với offline: **`413/413` dự đoán trùng khớp tuyệt đối** (`0` mismatches), `0/10` vi phạm lọc loài cây, Grad-CAM đạt.

---

### 2.6. Hướng dẫn tái lập phần web (`N5.4`)

- **Đường dẫn tài liệu trong kho mã:** **`README.md` (Mục 1 & Mục 2)**, nhánh **`feat/int8-torchscript-pc-v3`**. README sửa lần cuối ở commit **`d1f12d604`**, đã đẩy lên GitHub: `https://github.com/khanh51024/Federated-Learning-DoAn-TotNghiep/blob/d1f12d6047260f54d25e7bf01b2f93fb7dcc02aa/README.md`.
- Nội dung đã cập nhật đủ theo đúng quy trình tái lập từ đầu trên máy mới:
  1. Tạo môi trường ảo Python `3.11` và cài đặt phụ thuộc (`pip install -r requirements.txt`).
  2. Kéo checkpoint `.pt` thật từ Git LFS (`git lfs install` && `git lfs pull`, kích thước thật `4,3–19,1 MB` mỗi tệp trong `artifacts/model_bundles/pc_v3_s42/`).
  3. Quy trình nhập & gắn gói PC v3 (`scripts/import_pc_package.py` + `scripts/swap_web_models.py --name pc_v3_s42 --validation-only`, hoặc `scripts/build_registry.py` để kiểm cổng trên gói có sẵn).
  4. Lệnh chạy web (`python -m uvicorn web.app:app --host 0.0.0.0 --port 8088`).
  5. Lệnh chạy kiểm thử và cổng nghiệm thu (`$env:OMP_NUM_THREADS = "1"; python -m pytest -q` và `python scripts/update_status.py --full-gates`).
  6. Lệnh chạy Flower độc lập (`flower_deploy/`, `scripts/make_mini_partition.py`, `CHAY_FLOWER_DOC_LAP_MAY1.bat` / `CHAY_FLOWER_DOC_LAP_MAY2.bat`).
- **Kết quả kiểm chứng tái lập trên bản clone sạch (`2026-11-27`, `log/clean_clone_repro_20261127.log`):**
  - Clone sạch bằng `git clone` tự kéo đủ `42` tệp Git LFS (`296,95 MiB`, `.pt` gói `pc_v3_s42` dài `4,3–19,1 MB`).
  - Tạo venv Python `3.11` mới hoàn toàn và chạy `pip install -r requirements.txt` thành công (`exit = 0`, `283,0 s`).
  - `scripts/build_registry.py` thành công (`exit = 0`, `21` mô hình trong repo sạch không có `smoke/` local, đủ `14` mô hình `web_visible` gồm `13` của `pc_v3_s42` + `1` tham chiếu ngoài).
  - `uvicorn web.app:app` khởi động và trả HTTP `200` trên `/api/models` với đủ `14` mô hình (`ok = True, models = 14`).
  - Bộ `9` file test web, lõi FedAvg và Flower độc lập không cần bộ ảnh ngoài (`test_fedavg.py`, `test_model.py`, `test_parameters.py`, `test_partition.py`, `test_flower_deploy.py`, `test_web_static_frontend.py`, `test_web_bundle_metadata.py`, `test_published_demo_evidence.py`, `test_int8_torchscript.py`): **`95 passed`** (`14,91 s`, `exit = 0`). *(Hai file `test_integration.py` và `test_demo_server_contract.py` cần thêm thư mục `data/partitions_stage2_scratch_v3/` không đi theo Git; `artifacts/community_fl/` cũng được tạo ngoài Git qua script trong `README.md`.)*

---

## Ưu tiên 3 (bắt buộc ít hơn / tùy chọn)

### 3.1. Đối chiếu lại 3 mô hình chưa kiểm (`FedProx`, `MOON`, `SCAFFOLD-BN`)

- **không làm** — Ba mô hình `FedProx`, `MOON`, `SCAFFOLD-BN` chưa có trong gói web `pc_v3_s42`. Báo cáo giữ nguyên **`13` mô hình (`117 phép so`)** trên tập kiểm định `4.613` ảnh đã đối chiếu đạt.

---

### 3.2. Tài liệu bàn giao

- **Tài liệu & cấu trúc mã nguồn:** Xem **`README.md` (Mục 1–3)**, **`docs/ARCHITECTURE.md`**, **`docs/COMMUNITY_FL.md`**, **`docs/TICH_HOP_INT8_PC_V3.md`**, **`docs/SERVER_DEPLOY_20261005.md`**, **`docs/MODEL_REGISTRY.md`**.
- **Danh sách thư viện chính kèm phiên bản & giấy phép (`log/licenses_venv_20261127.json`, `log/licenses_vm_20261127.json`, `web/static/vendor/README.md`):**

| Nhóm | Thư viện | Phiên bản (VM / Dev) | Giấy phép (từ metadata gói) |
|---|---|---|---|
| Deep Learning / Suy luận | `torch` | `2.14.1+cpu` (VM) / `2.14.0+cpu` (Dev) | `Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT` |
| Deep Learning / Suy luận | `torchvision` | `0.29.1+cpu` (VM) / `0.29.0` (Dev) | `BSD` |
| ONNX Export & Runtime | `onnx` | `1.23.2` | `Apache-2.0` |
| ONNX Export & Runtime | `onnxruntime` | `1.31.0` | `MIT License` |
| Học liên kết (Flower) | `flwr` | `1.39.0` (VM) / `1.36.0` (Dev & `flower_deploy/`) | `Apache-2.0` |
| Giao tiếp gRPC | `grpcio` | `1.84.0` | `Apache-2.0` |
| Máy chủ Web / API | `fastapi` | `0.138.2` | `MIT` |
| Máy chủ ASGI | `uvicorn` | `0.49.0` | `BSD-3-Clause` |
| Tính toán & Đánh giá | `numpy`, `scipy`, `scikit-learn`, `pandas`, `pillow` | `2.4.6`, `1.17.1`, `1.9.1`, `3.0.6`, `12.3.0` | `BSD-3-Clause` / `MIT-CMU` (Pillow) |
| Kiểm thử | `pytest`, `httpx` | `9.1.1`, `0.28.1` | `MIT` / `BSD-3-Clause` |
| Giao diện Trình duyệt | `Chart.js`, `onnxruntime-web`, `Lucide boxes` | `4.4.1`, `1.20.1`, `1.59.0` | `MIT` (`Chart.js`, `onnxruntime-web`), `ISC` (`Lucide`) |

- **Hạn chế đã biết & việc chưa hoàn tất của phần web:**
  1. **Flower độc lập 2 thiết bị thật (`N4.4`):** đã chạy thật trên 2 laptop qua Wi-Fi/LAN. Lượt A (khởi tạo ngẫu nhiên) không học được. Lượt B (khởi tạo ImageNet) học được: FedAvg và FedProx đều lên `42,11%` trên `114` ảnh val sau 5 vòng, đủ log của máy chủ và từng client, có `machine_id` riêng cho mỗi máy. Còn thiếu ảnh chụp hai máy đang chạy, nếu thành viên chưa bổ sung vào `anh/`.
  2. **Trang Cộng đồng trên production:** đang ở `version 0`, phiên đóng (`"chưa chạy thật"` với người dùng ngoài, mới đo payload qua `e2e_community.py`).
  3. **Chưa có bộ phát hiện ngoài miền (OOD detector) riêng:** ảnh ngoài danh mục 38 lớp hoặc không phải lá vẫn được gán vào lớp gần nhất và chỉ có cờ `"is_uncertain"` dựa trên ngưỡng xác suất/margin.
  4. **Trang Chẩn đoán vẫn có vài chỗ nhắc FedAvg:** câu ghi chú dưới thư viện ảnh mẫu ("Mức nhận đúng tính theo... ở FedAvg") và tiêu đề trang Giới thiệu ("FedAvg đạt ...") vẫn lấy FedAvg làm mốc. Câu giới thiệu ba trang demo và chữ "tập kiểm tra" đã sửa trong bản `3e592d931`.
  5. **3 mô hình `FedProx`, `MOON`, `SCAFFOLD-BN`:** chưa nhập và chưa đối chiếu lại vào gói `pc_v3_s42`.
- **Phân công thực hiện phần web:** **`[họ tên thành viên web điền tại đây]`**
