# Đồ Án Tốt Nghiệp: Federated Learning trên PlantVillage với MobileNetV3-Small

> **Demo bảo vệ GĐ1/GĐ2 hiện tại:** xem [hướng dẫn web và nguồn số liệu](docs/WEB_DEMO_GD1_GD2.md). Trang web dùng ba nhánh mixed PlantVillage/PlantDoc đã ghim; phiên Flower 5 client localhost là smoke kỹ thuật trên ảnh nhiễu ngẫu nhiên (kiểm chứng hệ thống, không đo độ chính xác). Các lệnh và số liệu scratch trong phần lịch sử bên dưới không phải đối chứng chính của demo.

> **Nghiên Cứu & Triển Khai Hệ Thống Học Phân Tán (Federated Learning) Ứng Dụng Chẩn Đoán Bệnh Cây Trồng Trên Nền Tảng Flower Framework**

Hệ thống được tổ chức theo cấu trúc **Monorepo hoàn chỉnh**:
- **`src/`**: Toàn bộ lõi AI / Machine Learning / Federated Learning chuẩn hóa (`model`, `data`, `centralized`, `federated`, `common`).
- **`web/`**: Giao diện điều khiển, giám sát thời gian thực và suy luận song song (FastAPI Backend + giao diện sáng dạng báo cáo: 5 chương, 2 trang demo, phụ lục kỹ thuật).
- **`tests/`**: Bộ kiểm thử toán học & độ toàn vẹn (`test_fedavg.py`, `test_model.py`, `test_parameters.py`, `test_partition.py`, `test_integration.py` và hàng chục file khác — `ls tests/`). Chạy toàn bộ: `python -m pytest -q`.
- **`configs/`**: Cấu hình YAML cho phân hoạch dữ liệu (`partition_config.yaml`) — hiện là file duy nhất trong thư mục.
- **`legacy/`**: Pipeline Kaggle/stage* cũ, notebook, config và test của chúng — chỉ để tra cứu/tái lập lịch sử, chạy riêng ([legacy/README.md](legacy/README.md)).
- **`docs/`**: Hợp đồng model registry ([docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md)), Runbook vận hành ([docs/RUNBOOK.md](docs/RUNBOOK.md)), Giao thức thực nghiệm ([docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)), Sơ đồ kiến trúc Mermaid ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

> **Hướng chính thức (một chiều):** train NGOÀI repo (Kaggle/branch) → bundle + manifest + SHA-256 → `scripts/import_branch_demo.py` kiểm hash → `artifacts/registry.json` → web/báo cáo. Máy dev chỉ CPU, không train; engine trong repo là `src/`. Chi tiết: [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md).

> **Đánh giá dữ liệu, ảnh ngoài đồng và trao đổi trọng số (2026-10-21):** xem [báo cáo](docs/DANH_GIA_DU_LIEU_MO_HINH_FEDAVG_2026-10-21.md); hướng dẫn đo tốc độ hai máy trong LAN: [docs/HUONG_DAN_DO_TOC_DO_LAN.md](docs/HUONG_DAN_DO_TOC_DO_LAN.md).
> **Release dữ liệu v4 (ảnh ngoài đồng đã kiểm nhãn, chưa train):** [docs/DATASET_V4.md](docs/DATASET_V4.md); hướng dẫn chụp ảnh bổ sung: [docs/HUONG_DAN_CHUP_ANH.md](docs/HUONG_DAN_CHUP_ANH.md); cổng từ chối ảnh không phải lá: [docs/CONG_TU_CHOI_ANH_KHONG_PHAI_LA.md](docs/CONG_TU_CHOI_ANH_KHONG_PHAI_LA.md).

> **Trạng thái tiến độ:** xem [PROJECT_STATUS.md](PROJECT_STATUS.md) — file thống kê duy nhất, tự sinh bởi `python scripts/update_status.py`. Mọi con số accuracy trong repo phải truy được về `artifacts/registry.json`.

---

## 1. Hướng Dẫn Cài Đặt & Tái Lập Nhanh (Python 3.11)

### Bước 1: Tạo môi trường Python 3.11, cài thư viện và kéo tệp Git LFS
```powershell
# Tạo môi trường ảo Python 3.11 và cài đầy đủ phụ thuộc
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# Kéo các checkpoint .pt và tài sản ONNX/NPZ từ Git LFS (thiếu sẽ chỉ là tệp con trỏ ~130 byte)
git lfs install
git lfs pull
```

> Kiểm nhanh sau `git lfs pull`: các checkpoint trong `artifacts/model_bundles/pc_v3_s42/*/*.pt` phải là tệp nhị phân thật (~4,3–19,1 MB mỗi tệp, không phải con trỏ LFS ~130 byte). Tài sản học cộng đồng (`artifacts/community_fl/{feature_model.onnx,base_head.npz,eval_features.npz,community_manifest.json}`) nằm ngoài Git và được sinh lại bởi `scripts/export_community_feature_model.py` và `scripts/build_community_eval_features.py` (hoặc tự chạy trong `scripts/swap_web_models.py --name pc_v3_s42 --validation-only`). Ba tệp hợp đồng trong `artifacts/model_bundles/*/contract/` được giữ nguyên byte qua `.gitattributes`.

### Bước 2: Nhập gói mô hình PC v3 và đồng bộ registry (tái lập từ gói PC gốc)
Repository đã kèm sẵn gói đang dùng (`artifacts/active_bundle.json` -> `artifacts/model_bundles/pc_v3_s42`, 13 mô hình gồm 9 bản `fp32` và 4 bản `int8` động chỉ lớp Linear, `evidence_scope = validation_only`). Khi nhập lại từ gói giao của nhóm train PC (`pc_v3_ket_qua`):
```powershell
python scripts/import_pc_package.py --package ..\pc-v3-ket-qua\pc_v3_ket_qua --name pc_v3_s42 --report-dir ..\pc-v3-ket-qua\pc_v3_ket_qua\kiem_lai_web
python scripts/swap_web_models.py --name pc_v3_s42 --validation-only
```
Chỉ dựng lại danh mục và kiểm cổng `web_visible` trên gói sẵn có:
```powershell
python scripts/build_registry.py
```

### Bước 3: Khởi động Giao diện Web Dashboard & Chẩn Đoán Ảnh
```powershell
python -m uvicorn web.app:app --host 0.0.0.0 --port 8088
```
Mở trình duyệt tại: **`http://localhost:8088`** để xem báo cáo (5 chương), hai trang demo và phụ lục (chi tiết trong [docs/WEB_DEMO_GD1_GD2.md](docs/WEB_DEMO_GD1_GD2.md)):
Báo cáo (đọc theo thứ tự):
1. **Giới thiệu**: bài toán, ba câu hỏi nghiên cứu, kết quả chính.
2. **Dữ liệu**: hai nguồn ảnh, tập học/kiểm định/giữ riêng, mỗi client giữ phần nào của 38 nhóm; 12 cách chia dữ liệu.
3. **Phương pháp**: ba cách huấn luyện, thuật toán FedAvg/SCAFFOLD, thiết lập thí nghiệm, cách đánh giá.
4. **Kết quả**: bảng các mô hình của gói đang dùng (gói PC v3: 9 mô hình kèm 4 bản nén int8), phân tích lỗi; các mục cần tập kiểm thử (tập giữ riêng, khoảng tin cậy, độ tin cậy xác suất đã hiệu chuẩn) chỉ có khi gói có số đó.
5. **Kết luận**: trả lời câu hỏi nghiên cứu, hạn chế, hướng phát triển.

Demo: **Chẩn đoán ảnh** (SCAFFOLD làm mô hình chính với chuyển đổi `fp32` / `int8`, kèm ba cách nhận diện Local only, PlantVillage ngoài, Cộng đồng; tổng hợp 9 mô hình `fp32` + 4 bản `int8` động chỉ lớp Linear; Grad-CAM) và **Cộng đồng tham gia** (huấn luyện lớp cuối trong trình duyệt qua Web Worker, `~38.950` tham số).

**Phụ lục kỹ thuật** (liên kết ở chân trang): kiểm chứng số liệu, mã băm mô hình và kiểm thử hệ thống trên máy chủ.

### Bước 4: Chạy kiểm thử tự động & cổng nghiệm thu (Windows / Linux)
Đặt `OMP_NUM_THREADS=1` để ổn định khi chạy PyTorch/TorchScript song song trên CPU:
```powershell
$env:OMP_NUM_THREADS = "1"
python -m pytest -q

# Chạy toàn bộ cổng registry, provenance, đồng bộ docs và full test suite (sinh artifacts/final_acceptance.json):
python scripts/update_status.py --full-gates
```
Kiểm riêng bộ test web, lõi FedAvg và Flower độc lập (chạy trực tiếp trên bản clone sạch chỉ cần `git lfs pull`, không đòi hỏi bộ ảnh ngoài):
```powershell
$env:OMP_NUM_THREADS = "1"
python -m pytest tests/test_fedavg.py tests/test_model.py tests/test_parameters.py tests/test_partition.py tests/test_flower_deploy.py tests/test_web_static_frontend.py tests/test_web_bundle_metadata.py tests/test_published_demo_evidence.py tests/test_int8_torchscript.py -v
```
*(Ghi chú: `tests/test_integration.py`, `tests/test_demo_server_contract.py` và một phần bộ kiểm thử đầy đủ trong `update_status.py --full-gates` cần thêm thư mục dữ liệu phân hoạch `data/partitions_stage2_scratch_v3/` không nằm trong Git.)*

### Bước 5: Chạy Flower độc lập (`flower_deploy/`) bằng `SuperLink` / `SuperNode` (`flwr 1.36.0`)
Triển khai MobileNetV3-Small trên hai máy vật lý (hoặc 2 `flower-supernode` trong LAN, cờ `--insecure` dùng nội bộ LAN):
```powershell
# 1. Tạo phân hoạch mini non-IID Dirichlet (alpha = 0,1) chỉ từ train (đánh giá bằng val, không dùng test):
python scripts/make_mini_partition.py --clients 0,1 --out tmp/flower_mini

# 2. Máy 1 (Server + Client 0): bật flower-superlink (9091-9093), flower-supernode client 0 và flwr run FedAvg (5 vòng)
.\CHAY_FLOWER_DOC_LAP_MAY1.bat
# Hoặc chạy FedProx (proximal_mu = 0,01): .\CHAY_FLOWER_DOC_LAP_MAY1.bat fedprox 5

# 3. Máy 2 (Client 1 trên laptop 2 — gói tự chạy kèm sẵn Python 3.11 + flwr 1.36.0 + torch, không cần cài thêm): giải nén `tmp/flower_deploy_laptop2.zip` (tạo bởi `scripts/build_flower_deploy_package.py`) rồi chạy:
.\CHAY_FLOWER_DOC_LAP_MAY2.bat <IP_LAN_MAY_1>
```
Log JSONL từng vòng được ghi tại `tmp/flower_deploy_logs/server_run_*.jsonl` và `tmp/flower_deploy_logs/client_XX_run_*.jsonl` (trên Máy 2 nằm trong thư mục `tmp/flower_deploy_logs/` của gói giải nén).

### Bước 6: Huấn luyện Smoke Cục Bộ (tùy chọn)
```powershell
python -m src.centralized.train --smoke --epochs 1
python -m src.federated.server_app --smoke --rounds 2 --num-clients 5
```
---

## 2. Triển Khai Phân Tán Thực Tế Trên Nhiều Máy / Tiến Trình (Network Deployment)

Flower cho phép chạy máy chủ và các máy khách trên các tiến trình hoặc máy tính vật lý độc lập qua mạng:

### Khởi động Server thật (khuyến nghị dùng launcher):
```powershell
.\scripts\start_real_flower_server.ps1 `
  -Rounds 10 `
  -NumClients 5 `
  -LocalEpochs 1 `
  -Seed 42 `
  -Port 8089 `
  -EvaluationDatasetRoot D:\PlantVillage `
  -RejectSuspicious
```

Server launcher mặc định **bắt buộc client dùng dữ liệu PlantVillage thật**. Probe RTT chạy ở `port + 1` (ví dụ `8090`). `-EvaluationDatasetRoot` là tùy chọn nhưng được khuyến nghị cho nghiệm thu: server chỉ dùng `global_val/global_test` để đánh giá global model sau FedAvg, không dùng dữ liệu training của client. Nếu bật evaluator, mọi đường dẫn held-out trong manifest phải resolve thật.

### Khởi động 5 Clients trên các máy/process độc lập:
```powershell
# Ví dụ Client 0
.\scripts\start_real_flower_client.ps1 `
  -ClientId 0 `
  -Server <IP_SERVER>:8089 `
  -DatasetRoot D:\PlantVillage `
  -PartitionDir data\partitions_stage2_scratch_v3\label100
```

Đổi `-ClientId` thành `1..4` cho các client còn lại. Mỗi client chỉ cần sở hữu **ảnh thuộc local partition của chính nó**. Launcher chạy `preflight_client_partition.py` theo `client_XX.csv`; không bắt mỗi client phải có toàn bộ 54.305 ảnh. Nếu thiếu bất kỳ ảnh local nào, client dừng thay vì fallback synthetic.

Server chỉ aggregate update khi client hợp lệ theo policy hiện tại, đồng thời lưu RTT probe, local train time, update norm, seed, partition ID/hash, client-manifest hash, validator status và checkpoint global model.

---

## 3. Cấu Trúc Mã Nguồn Chuẩn Hóa (Monorepo Directory Tree)

```text
Federated-Learning-DoAn-TotNghiep/
├── README.md                # Hướng dẫn toàn diện đồ án
├── requirements.txt         # Sàn phiên bản tối thiểu (>=), không phải lock; legacy/requirements-train.lock là bản ghim của pipeline cũ
├── pyproject.toml           # Cấu hình project & tools
├── .env.example             # Biến môi trường mẫu
│
├── src/                     # MÃ NGUỒN LÕI HỆ THỐNG
│   ├── model/               # Kiến trúc MobileNetV3-Small (Pretrained & Scratch)
│   │   ├── mobilenetv3.py
│   │   └── __init__.py
│   │
│   ├── data/                # Nạp dữ liệu PlantVillage & Phân hoạch Dirichlet
│   │   ├── plantvillage.py   # cùng split.py, partition.py, partitioner.py,
│   │   └── …                 # dirichlet_split.py, leaf_groups.py, dataset.py, transforms.py, fedavg.py, metrics.py
│   │
│   ├── centralized/         # Baseline học tập trung (train + evaluate; suy luận ảnh nằm ở web/services/model_service.py)
│   │   ├── train.py
│   │   └── evaluate.py
│   │
│   ├── federated/           # Flower FedAvg, Telemetry & Weight Inspector
│   │   ├── client_app.py    # Flower ClientApp & vòng đời huấn luyện cục bộ
│   │   ├── server_app.py    # Flower ServerApp & FedAvg điều phối mạng
│   │   ├── strategy.py      # Thuật toán FedAvg w_(t+1) = sum(n_k * w_k) / sum(n_k)
│   │   ├── community.py     # Vòng FL cộng đồng qua web (không cần máy client riêng)
│   │   ├── update_validator.py # Cổng kiểm update: từ chối NaN/inf/sai shape/dtype; norm vượt ngưỡng chỉ bị gắn cờ (loại hẳn khi chạy --reject-suspicious-updates)
│   │   ├── telemetry.py     # Đo đạc Loss != Latency, RTT, train time
│   │   ├── weight_inspector.py # Thống kê L2 norm, Update Norm ||Delta_k||_2
│   │   └── faulty_client.py # Giả lập client lỗi/tấn công (cùng network_probe.py)
│   │
│   └── common/              # Tiện ích dùng chung
│       ├── metrics.py       # Macro-F1 & ma trận nhầm lẫn
│       ├── checkpoint_io.py # Nạp .pt/.pth với weights_only=True (không mở pickle tùy ý)
│       ├── logging.py       # Định dạng log chuẩn
│       └── config.py        # YAML config loader
│
├── web/                     # ỨNG DỤNG WEB QUAN SÁT & SUY LUẬN
│   ├── app.py               # FastAPI: chỉ mount router
│   ├── routers/             # monitoring.py, inference.py, training.py, community_fl.py
│   ├── services/model_service.py  # MỘT CỬA inference — chỉ mở cho model đã qua cổng web_visible của registry
│   ├── state.py             # trạng thái background task + Flower demo
│   └── static/              # Giao diện báo cáo + demo (HTML/CSS/ES module, không bước build)
│       ├── index.html       # Báo cáo 5 chương · Demo (Chẩn đoán, Học phân tán) · Phụ lục kỹ thuật
│       ├── admin/           # Trang quản trị /quan-tri (admin.html + admin.js)
│       ├── css/{style,pages}.css
│       ├── js/app.js        # khởi động; js/core/ (router, store, api, charts, status, theme, motion, flnet, crosshair), js/pages/ (mỗi bước một file)
│       ├── samples/demo/    # 19 ảnh mẫu có nhãn thật + catalog.json (scripts/build_demo_gallery.py)
│       ├── fonts/           # Be Vietnam Pro + Source Serif 4 (tiêu đề) + JetBrains Mono, tự host
│       └── vendor/          # Chart.js 4.4.1 ghim phiên bản
│
├── legacy/                  # PIPELINE CŨ (Kaggle/stage*) — chỉ tra cứu, chạy riêng
│   ├── fl_training/ stage1_compat/ stage2_matched/ stage2_scratch/ experiments/
│   ├── tests/               # pytest legacy/tests
│   └── configs/ scripts/ *.ipynb release_manifest_v*.json
│
├── tests/                   # BỘ KIỂM THỬ TOÁN HỌC & ĐỘ TOÀN VẸN (liệt kê một phần — `ls tests/`)
│   ├── test_fedavg.py       # Kiểm định trọng số toán học FedAvg
│   ├── test_model.py        # Kiểm định MobileNetV3-Small & 38 lớp
│   ├── test_parameters.py   # Kiểm định trích xuất, nạp & SHA-256 hash
│   ├── test_partition.py    # Kiểm định phân hoạch Dirichlet & đói dữ liệu
│   ├── test_integration.py  # Kiểm thử tích hợp luồng 5 clients x 1 round
│   ├── test_registry.py     # Hợp đồng registry: hash, cổng web_visible, trạng thái
│   ├── test_deployment_policy.py # Chính sách CLI deployment: bắt buộc chọn --reject-suspicious-updates hoặc --observe-only (IP xa bị 503: xem test_training_auth.py)
│   └── test_community_fl.py # Vòng FL cộng đồng & cổng num_examples
│
├── configs/                 # CẤU HÌNH PHÂN HOẠCH DỮ LIỆU
│   └── partition_config.yaml
│
├── artifacts/               # SẢN PHẨM THỰC NGHIỆM (cây thật: `ls artifacts/`)
│   ├── registry.json        # NGUỒN SỰ THẬT: mọi con số accuracy phải truy về đây
│   ├── canonical_manifest.json # Manifest chuẩn của bản build registry
│   ├── checkpoints/         # plantvillage_traced.pt, federated_network_global.pt, attack_matrix_{observe,reject}.pt, smoke/
│   │                        # Hai slot canonical centralized_best.pt / fedavg_best.pt KHÔNG có trên máy dev này
│   │                        # (registry ghi checkpoint_status=missing_on_this_machine, web_visible=false)
│   ├── branch_demo/         # Bundle train ngoài repo đã kiểm hash — nguồn model web_visible thật sự
│   └── metrics/             # centralized_results.json, fedavg_results.json, telemetry_history.json, network_flower_history*.json, …
│
└── docs/                    # BÁO CÁO & PHẢN BIỆN KHOA HỌC
    ├── EXPERIMENT_PROTOCOL.md # Giao thức thực nghiệm đóng băng
    ├── ARCHITECTURE.md      # Sơ đồ kiến trúc Mermaid (Centralized, Flower, Client, FedAvg)
    ├── MODEL_REGISTRY.md   # Hợp đồng nguồn sự thật (registry)
    ├── COMMUNITY_FL.md      # FL cộng đồng + trang quản trị /quan-tri
    ├── AWS_DEPLOYMENT_GUIDE.md # Triển khai EC2/uvicorn
    └── RUNBOOK.md          # Lệnh vận hành hiện hành
```

---

## 4. Trạng Thái Kết Quả Đối Sánh

> **Quan trọng:** nguồn sự thật duy nhất về model/checkpoint/metrics là `artifacts/registry.json` (hợp đồng trong [docs/MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md)). Các sự thật đã được registry xác nhận (2026-10-09):
>
> 1. **Checkpoint canonical (FedAvg 99,09% / Centralized 98,25%) KHÔNG còn trên máy** — chỉ còn metrics JSON của run Kaggle. Số liệu này chỉ được trích dẫn kèm nhãn "metrics-only / historical".
> 2. Các checkpoint smoke (acc=1.0) từng ghi đè slot canonical đã được **cách ly** vào `artifacts/checkpoints/smoke/` và code đã chặn smoke ghi lại.
> 3. Demo web dùng họ **published_demo** (pretrained mixed PV+PlantDoc, hash-verified) — hoạt động bình thường, ghi rõ là DEMO.
> 4. Provenance hiện `UNVERIFIED` — đúng như thật, sẽ chuyển `verified` sau khi tái chạy run canonical với dataset gốc.


---

## 5. Quy Trình Nghiệm Thu Khoa Học Khuyến Nghị

### 5.1. Kiểm tra trạng thái trước demo

```powershell
.\.venv\Scripts\python.exe scripts\pre_demo_check.py --dataset-root D:\PlantVillage
```

Kết quả `ready` mới có nghĩa là toàn bộ scientific gates đã hoàn tất. `technical_demo_ready` chỉ có nghĩa code/demo kỹ thuật chạy được nhưng còn thiếu bằng chứng khoa học thật.

### 5.2. Chạy bộ thực nghiệm thật nhiều seed

```powershell
.\scripts\run_real_multiseed_report.ps1 `
  -DatasetRoot D:\PlantVillage `
  -CentralizedEpochs 10 `
  -FederatedRounds 10 `
  -Seeds 42,123,2026
```

Script sẽ preflight toàn bộ PlantVillage, chạy Centralized và các điều kiện FedAvg `label100`, `label1`, `label01`, `quantity01` cho từng seed, sau đó sinh mean/std tại:

```text
artifacts/report_experiments/multiseed_real_summary.json
artifacts/report_experiments/multiseed_real_summary.csv
```

Các seed trên thay đổi model initialization/DataLoader shuffle trên partition manifests hiện có; chưa đại diện cho partition-seed variance.

### 5.3. Khóa một run thật thành verified artifact

Sau khi một run `mode=real` hoàn tất và dataset preflight PASS:

```powershell
.\.venv\Scripts\python.exe scripts\promote_verified_run.py `
  artifacts\report_experiments\<TIMESTAMP> `
  --scenario label1
```

Promotion chỉ thành công khi `mode=real`, `scientific_accuracy_valid=true`, preflight PASS và đủ checkpoint/metrics. Artifact được sao chép vào `artifacts/verified/<promotion_id>/` cùng SHA-256 và `verified_manifest.json`; smoke/demo run không thể promote.

### 5.4. Nguyên tắc báo cáo

- Không lấy accuracy/F1/loss từ smoke/synthetic làm kết quả khoa học.
- Không dùng canonical lịch sử đang `UNVERIFIED` để kết luận.
- Network latency phải phân biệt `probe_rtt_ms` từng client với `estimated_comm_overhead_ms` của round.
- Kết quả chính nên báo cáo `mean ± std` qua nhiều training seeds.
- Faulty-client experiment phải nêu rõ policy `observe-only` hay `reject-suspicious` và ngưỡng validator.


### 5.5. Một lệnh chạy scientific network 1 server + 5 clients trên cùng máy

Để nghiệm thu pipeline Flower network thật bằng 6 process độc lập trên một máy trước khi chuyển sang nhiều máy vật lý:

```powershell
.\scripts\run_local_5client_scientific_network.ps1 `
  -DatasetRoot D:\PlantVillage `
  -Scenario label1 `
  -Rounds 5 `
  -LocalEpochs 1 `
  -Seed 42
```

Script tự thực hiện theo thứ tự:

1. full-path preflight PlantVillage;
2. khởi động Flower server thật trên `127.0.0.1:8089`;
3. khởi động 5 Flower client process độc lập;
4. bắt buộc mọi client báo `data_mode=real`;
5. chạy held-out `global_val/global_test` thật tại server;
6. lưu RTT per-client, update norm, audit status, checkpoint global;
7. chạy `validate_network_artifact.py`;
8. chỉ khi mọi scientific gate PASS mới chạy `promote_verified_network_run.py`;
9. copy artifact hợp lệ vào `artifacts/verified_network/<promotion_id>/` kèm SHA-256 và `verified_network_manifest.json`.

Có thể kiểm tra command flow mà không khởi động training:

```powershell
.\scripts\run_local_5client_scientific_network.ps1 `
  -DatasetRoot D:\PlantVillage `
  -Scenario label1 `
  -Rounds 3 `
  -Seed 123 `
  -DryRun
```

Artifact smoke/synthetic sẽ bị `validate_network_artifact.py` từ chối và không thể promote vào thư mục verified.
