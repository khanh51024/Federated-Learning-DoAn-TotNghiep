# PROMPT TỔNG HỢP — Sinh lại file học 1 lần + tài liệu demo

> **Cách dùng:** Copy nguyên khối "PROMPT" bên dưới, dán vào Cursor/Claude Code khi muốn **tạo lại** hoặc **cập nhật** file học 1 lần (ví dụ sau khi đổi gói mô hình, đổi số liệu, thêm trang mới trên web).
>
> **Output mong muốn:** đúng 2 file, không ghi file khác.

---

## PROMPT

````
Hãy đọc toàn bộ tài liệu liên quan tới WEB, SỐ LIỆU và DEMO của dự án trong repo này, rồi tổng hợp thành **MỘT file học duy nhất** để một người đọc **một lần** là nắm được toàn bộ đồ án và tự quay được video demo.

## Ngữ cảnh

- Dự án: đồ án tốt nghiệp **Federated Learning (học liên kết)** nhận diện bệnh trên 38 nhóm cây trồng.
- Mục đích tài liệu: giao diện chính gặp **hội đồng bảo vệ** vào **ngày mai**. Người đọc **không phải chuyên gia AI** — phải hiểu được bằng lời bình dân, tránh thuật ngữ kỹ thuật.
- Web demo chạy tại `https://datn.tranngochung.id.vn`.

## Các nguồn BẮT BUỘC phải đọc

Đọc các file sau (dùng Read/Grep, không đoán):

**Nhóm web & demo**
- `docs/WEB_DEMO_GD1_GD2.md`
- `docs/KICH_BAN_DEMO_WEB_2026-12-02.md`
- `docs/KE_HOACH_BAO_VE_2026-12-02.md`
- `docs/HUONG_DAN_DEMO_THU_CONG.md`
- `docs/COMMUNITY_FL.md`
- `docs/ARCHITECTURE.md`
- `docs/MODEL_REGISTRY.md`
- `docs/THAY_MO_HINH_WEB.md`
- `docs/RUNBOOK.md`
- `docs/HUONG_DAN_DO_TOC_DO_LAN.md`
- `web/static/index.html` (cấu trúc menu, tab con, id của từng nút)

**Nhóm số liệu**
- `docs/CAU_HOI_BAO_VE_2026-10-19.md`
- `docs/EXPERIMENT_PROTOCOL.md`
- `docs/KIEM_CHUNG_PHAN_TAN_TAP_TRUNG.md`
- `docs/DANH_GIA_DU_LIEU_MO_HINH_FEDAVG_2026-10-21.md`
- `docs/GD4_NEN_LUONG_TU_HOA_2026-10-26.md`
- `docs/DATASET_V4.md`
- `docs/TONG_HOP_FEDERATED_LEARNING.md`
- `docs/REVIEW_HOAN_THIEN_2026-10-25.md`
- `artifacts/registry.json` ← **nguồn số liệu duy nhất mà web đọc** (đọc `models[]`, lấy `metrics.overall/plantvillage/plantdoc`, `web_visible`, `display_label`)
- `artifacts/client_shard_class_counts.json` ← số ảnh & số nhóm từng client
- `artifacts/status_report.json` ← `readiness`, `gates`, `web_visible_models`
- `artifacts/final_acceptance.json` ← kết quả nghiệm thu
- `artifacts/weight_exchange_audit.json`, `artifacts/pre_demo_check.json`
- `web/static/samples/demo/catalog.json` ← danh sách 19 ảnh mẫu

**Các file đã tồn tại, dùng làm mẫu về văn phong (đọc để giữ nhất quán, không xoá)**
- `docs/GIAI_THICH_DE_DUNG_2026-12-02.md`
- `docs/FILE_HOC_1_LAN_2026-12-02.md` ← nếu đã tồn tại, dùng làm **khung chuẩn** và cập nhật nội dung

## Yêu cầu về nội dung file output

File output: `docs/FILE_HOC_1_LAN_2026-12-02.md` (ghi đè bản cũ nếu có).

Cấu trúc bắt buộc:

0. **Mở đầu** — câu chuyện bài toán (không kỹ thuật), 1 câu tóm tắt đồ án để mở lời, **3 câu hỏi nghiên cứu** + trả lời ngắn, và mục "kết quả xấu là đứng đắn".
1. **Mọi khái niệm** — mô hình, dữ liệu/nhãn, huấn luyện, epoch/round, trọng số, **non-IID**, **Dirichlet α**, **Top-1 vs Macro-F1**, PlantVillage vs PlantDoc, Grad-CAM, Flower, **SHA-256**, BatchNorm, SCAFFOLD, **0/8 cổng thắng**, và bảng "từ khóa kỹ thuật hiểu 1 dòng". Mỗi khái niệm dùng **ẩn dụ đời thường** + 1 câu giải thích ngắn.
2. **Số liệu** — bảng dữ liệu (bản phát hành, các tập, cách chia 5 client), bảng số chính (Centralized / FedAvg / SCAFFOLD / 5 Local-only × Top-1, Macro-F1, PlantVillage, PlantDoc) lấy **trực tiếp từ `artifacts/registry.json`**, đường cong theo α, 3 dạng lệch dữ liệu, bảng "ngoài đồng", chi phí truyền thông & nén, số liệu kỹ thuật đã kiểm chứng, bảng **phân biệt hai bộ số (4.613 ảnh vs 13.101 ảnh)**, và bảng "10 giây để nhớ".
3. **Web: từng mục, từng nút** — bản đồ 8 mục + phụ lục, rồi mỗi trang: thấy gì, các nút cần biết (đúng nhãn nút trong HTML), nói gì. Phải liệt kê **7 tab con của chương 4** và **3 tab của Demo Chẩn đoán**.
4. **Kịch bản quay video** — bảng 8 cảnh (A–H) với trang, thời lượng, thao tác; lời dẫn viết sẵn cho từng cảnh; câu chốt cuối video; checklist kỹ thuật quay; phương án dự phòng.
5. **Bảng tra cứu nhanh** — "hội đồng hỏi gì → mở ở đâu → chỉ vào ô nào" (ít nhất 17 dòng), bảng "câu hỏi khó → câu trả lời ngắn" (ít nhất 13 dòng), và 5 lỗi tai thường gặp khi demo.
6. **Checklist 30 giây trước khi lên.**
7. **Danh sách tài liệu liên quan** — chia 3 nhóm (web & demo / số liệu & kết quả / file dữ liệu thô), mỗi file kèm 1 dòng "vai trò".
8. **Một trang tóm tắt** để in ra cắt ra bàn.

## Quy tắc bắt buộc

- **Không bịa số liệu.** Mọi con số phải truy được về `artifacts/registry.json` hoặc tài liệu gốc. Nếu không tìm thấy nguồn thì ghi "chưa xác minh" thay vì đoán.
- **Phân biệt rõ 2 bộ số**: mục 4.1–4.6 (tập kiểm định 4.613 ảnh, số trình bày ở chương 5) vs mục 4.7 (quét riêng 13.101 ảnh). Không bao giờ so trực tiếp.
- **Dùng số Việt Nam** (96,86%; 0,9629) và **phân cách nghìn bằng dấu chấm** (4.613).
- **Tránh thuật ngữ kỹ thuật** ở phần giải thích; khi buộc phải dùng thì luôn kèm 1 dòng giải thích đời thường.
- Mọi **lời dẫn** viết ở dạng nói tự nhiên, có thể đọc thành tiếng; giữ giọng "em".
- **Mọi nút/tab/đường dẫn phải đúng với `web/static/index.html`**.
- Dùng bảng Markdown cho mọi bảng số liệu. Dùng `> ` cho lời dẫn để chép ra giấy.
- Ghi chú ở đầu file: "Đọc một lần từ đầu đến cuối ~45–60 phút; đây là file duy nhất cần đọc; các file khác chỉ để tra cứu sâu".

## Bước cuối

1. Ghi file `docs/FILE_HOC_1_LAN_2026-12-02.md`.
2. In ra **báo cáo ngắn** (không quá 30 dòng) gồm: đường dẫn file đã ghi, số dòng, danh sách nguồn đã đọc, các con số **đã đối chiếu trực tiếp với registry.json** (dạng bảng nhỏ), và **những điểm bạn KHÔNG xác minh được** (để người đọc tự kiểm lại trước khi bảo vệ).
3. **Không** sửa file nào khác. **Không** chạy lệnh huấn luyện. **Không** đụng vào `artifacts/`.
````

---

## PROMPT PHỤ (chạy sau, nếu muốn tách prompt theo từng phần)

### A. Prompt cho "chỉ phần số liệu"

````
Đọc `artifacts/registry.json`, `artifacts/client_shard_class_counts.json`, `artifacts/status_report.json`, `artifacts/final_acceptance.json`.
Xuất ra bảng Markdown: mỗi model có `web_visible=true` → `display_label`, Top-1 tổng, Macro-F1, Top-1 PlantVillage, Top-1 PlantDoc.
Kèm bảng client (n_k, số nhóm), bảng số nhóm có ≥90% ảnh ở một client.
Sau đó viết 5 câu tóm tắt bằng lời bình dân: "ý chính của bảng này là gì". Không suy diễn số nào không có trong JSON.
````

### B. Prompt cho "chỉ phần web"

````
Đọc `web/static/index.html` và các file `web/static/js/pages/*.js`.
Lập bản đồ: mỗi route (`data-route`) → id section → các subtab (`data-subtab`, `data-diag-tab`) → các nút (`id`, `data-*`) với nhãn hiển thị thật.
Sau đó viết cho mỗi trang: "thấy gì / bấm gì / nói gì", dùng lời đời thường.
Đối chiếu với `docs/WEB_DEMO_GD1_GD2.md` và `docs/KICH_BAN_DEMO_WEB_2026-12-02.md`, ghi rõ chỗ nào lệch.
````

### C. Prompt cho "kiểm tra file đã tồn tại"

````
Kiểm tra `docs/FILE_HOC_1_LAN_2026-12-02.md` (và `docs/GIAI_THICH_DE_DUNG_2026-12-02.md` nếu có) xem có câu nào sai so với `artifacts/registry.json` hay `web/static/index.html` không.
Xuất ra bảng: câu nào trong file | số trong file | số đúng | nguồn | cần sửa.
Chỉ sửa sau khi báo cáo, và chỉ sửa trong `docs/FILE_HOC_1_LAN_2026-12-02.md`.
````

---

## GHI CHÚ NHANH

| Mục đích | File |
|---|---|
| **Học 1 lần** (đọc vào tối nay) | `docs/FILE_HOC_1_LAN_2026-12-02.md` |
| **Bản giải thích dễ hiểu chi tiết** | `docs/GIAI_THICH_DE_DUNG_2026-12-02.md` |
| **Kịch bản quay chi tiết** | `docs/KICH_BAN_DEMO_WEB_2026-12-02.md` |
| **Câu hỏi hội đồng + gợi ý trả lời** | `docs/CAU_HOI_BAO_VE_2026-10-19.md` |
| **Cập nhật lại file học 1 lần** | Dùng PROMPT ở trên |
