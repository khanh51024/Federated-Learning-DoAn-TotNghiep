# Kế hoạch bảo vệ đồ án — 02/12/2026

Đề tài: *Nghiên cứu và xây dựng hệ thống học liên kết (Federated Learning) cho phát hiện sâu bệnh cây trồng qua ảnh trên dữ liệu phân tán, không đồng nhất giữa các cơ sở nông nghiệp*

Nhóm: Trần Ngọc Hưng (2212377), Nguyễn Hoàng Nam Khánh (2212391), Trần Vũ Thành Luân (2212410) — GVHD: ThS. Trần Vĩnh Phúc.

Tài liệu này ghi lại: (1) bảng đối chiếu số liệu giữa web, kho mã và luận văn cuối; (2) kịch bản trình bày 15 phút; (3) quy trình demo trực tiếp 3 phương án; (4) bộ câu hỏi dự đoán của hội đồng và cách trả lời.

Bản ngày 2026-12-01, sau khi đối chiếu lại toàn bộ với `bao-cao_datn_federated-learning_hoan-thien.pdf` (130 trang) và web đang chạy tại `https://datn.tranngochung.id.vn`.

---

## 1. Bảng đối chiếu: web ↔ kho mã ↔ luận văn

### 1.1. Danh tính gói đang phục vụ (đã khớp)

| Mục | Giá trị | Nơi xác nhận |
|---|---|---|
| protocol_id | `mixed_pv_pd_v3_pc_r4_seed42_validation` | `/api/evidence/summary` → `identity` |
| release_manifest_sha256 | `6d2c6b40…d252` | cùng nguồn, khớp `docs/pc_v3_ket_qua/code/CODE_MANIFEST.json` |
| validation_manifest_sha256 | `50941236…f6f` | cùng nguồn |
| seed phục vụ | 42 | `/api/evidence/summary` |
| tập kiểm định | 4.613 ảnh = 4.344 PlantVillage + 269 PlantDoc | `/api/models` → `metrics_summary.overall_count` |
| mô hình phục vụ | 14 mô hình (2 trần tập trung + FedAvg + SCAFFOLD + 5 Local-only + 5 bản int8 + 1 tham chiếu PV) | `/api/models` → `count` = 14 |

### 1.2. Số chính đã đối chiếu ba chiều

| Số | Web | Luận văn | Mã | Khớp |
|---|---|---|---|---|
| Tập huấn luyện | 37.238 (`/api/evidence/partitions` → `total_train`) | Bảng 3.2: 37.238 | `PARTITION_V5_LOCK.json` | ✅ |
| Chia 5 client (α = 0,1, seed 42) | 5.434 / 7.858 / 5.376 / 8.495 / 10.075 | Bảng 3.3 | `pc_v3_ket_qua/results/p6` | ✅ |
| Tập kiểm định | 4.613 | mục 5.1, Bảng A.1 | `pc_v3_s42` | ✅ |
| Centralized AdamW Top-1 | 0,96857 | 0,9676 ± 0,0012 (bản lưu cuối) | `models/centralized_adamw` | ✅ |
| Centralized AdamW Macro-F1 | 0,96288 | 0,9622 ± 0,0009 (điểm đánh giá cuối) | Bảng A.1 | ✅ |
| Centralized SGD Macro-F1 | 0,95494 | 0,9545 ± 0,0007 | `models/centralized_sgd` | ✅ |
| FedAvg α = 0,1 Macro-F1 | 0,88322 | 0,8829 ± 0,0034 | `models/fedavg` | ✅ |
| SCAFFOLD α = 0,1 (web) | 0,90132 | 0,9013 (Bảng 5.5, seed 42 vòng 40) | `models/scaffold` | ✅ |
| SCAFFOLD α = 0,1 (TB 3 seed) | — | 0,9008 ± 0,0157 (Bảng 6.2) | `P6_RESULT.json` | ✅ |
| Local-only Macro-F1 | 0,2739 – 0,3670 | 0,3375 ± 0,0005 (TB 5 client, α = 0,1) | `models/local/*` | ✅ |
| Cổng thắng | — | 0/8 phép so; SCAFFOLD-BN 0/4 | `E1_RESULT.json`, `E2/E3_RESULT.json` | ✅ |
| EXT-FINAL | — | 0,10 – 0,17 (440 ảnh, 7 lớp) | `Bảng B.4` | ✅ |
| Truyền thông | — | 62,76 MB/vòng; 2.510 MB (3,1×); SCAFFOLD 5.001 MB; fp16 47,07 MB | `E4_RESULT.json` | ✅ |
| int8 | — | 6,24 → 4,36 MB (−30%); tĩnh sụp 0,0444 | `models/int8_dynamic_linear/*` | ✅ |

### 1.3. Hai bộ số trên web — phải phân biệt khi trả lời

| | Mục 4.1 – 4.6 | Mục 4.7 |
|---|---|---|
| Tập | Kiểm định 4.613 ảnh của đề tài | Quét riêng trên bộ thử 13.101 ảnh |
| Hạt giống | 42 (web phục vụ) | Trung bình 3 hạt giống |
| Số tiêu biểu | Centralized 96,86%; FedAvg 91,16% | Tập trung 97,69%; phân tán 96,97% → 93,93% |
| Vai trò | **Số trình bày ở chương 5** | Số độ nhạy theo mức lệch, giữ lại |

Câu chốt dùng chung: *"Cả hai đúng nhưng khác tập đo. Số em trình bày ở chương 5 là số trên tập kiểm định 4.613 ảnh; mục 4.7 là một lần quét tham số riêng trên 13.101 ảnh, em giữ để so sánh độ nhạy theo mức lệch, không so trực tiếp với nhau."*

### 1.4. Các số đã loại bỏ khỏi tài liệu bảo vệ

Trong `docs/CAU_HOI_BAO_VE_2026-10-19.md` và `docs/HUONG_DAN_DEMO_THU_CONG.md` đã xoá hết số của protocol cũ: 52.464 ảnh huấn luyện, 6.746 ảnh kiểm định, 7.005 ảnh hiệu chỉnh, 10.921 ảnh thử, 19.160 ảnh ngoài đồng. Các con số này vẫn còn trong `docs/EXPERIMENT_PROTOCOL.md` và `docs/DATASET_V4.md` **đúng vai trò** (mục 8a ghi rõ "gói trước, giữ để lùi") — không xoá, chỉ không dùng để trả lời hội đồng.

---

## 2. Kịch bản trình bày — 15 phút

### 2.1. Chia người nói

| Phần | Thời lượng | Người nói | Nội dung |
|---|---|---|---|
| 1. Mở bài | 1,5 phút | Hưng | Bài toán: ảnh bệnh cây rải rác nhiều nơi, không gom được vì sở hữu/riêng tư/chi phí. Câu hỏi của đề tài: *khi huấn luyện trên dữ liệu phân tán không đồng nhất, FL tiệm cận mô hình tập trung đến mức nào, và có vượt được baseline phân tán không?* |
| 2. Dữ liệu | 2 phút | Khánh | 57.091 ảnh, 38 lớp, hai nguồn (PlantVillage phòng thí nghiệm + PlantDoc ngoài đồng). Chia 37.238 / 4.613 / 4.225 / 11.015. Dirichlet α, 5 client, α = 0,1 → mỗi client chỉ có 20–27 lớp; 18/38 lớp có ≥ 90% ảnh nằm ở một client. |
| 3. Phương pháp | 2 phút | Luan | MobileNetV3-Small, 3 đường huấn luyện (Tập trung / FedAvg / Local-only) dùng chung một hàm học; 2 trần tập trung (AdamW + SGD) để so công bằng; 5 thuật toán chịu non-IID; luật ghi trước và mã băm SHA-256 khoá đặc tả trước khi chạy. |
| 4. Kết quả chính | 4 phút | Hưng | Bảng 5.1 (đường cong α), Bảng 5.3 (0/8), Bảng 6.2 (chọn mô hình), Bảng 5.7 (kiểm thử cuối). Nói thẳng kết quả âm. |
| 5. Hệ thống & demo | 3 phút | Luan | Kiến trúc web, chứng minh trọng số truyền đúng, quy mô demo 2 laptop. **Chuyển sang demo ở đây.** |
| 6. Hạn chế & việc chưa làm | 1,5 phút | Khánh | EXT-FINAL sụp, 24/38 lớp không có PlantDoc, SCAFFOLD dao động, chưa có secure aggregation, chưa có bộ sinh phân hoạch gốc trong kho mã. |
| 7. Kết luận | 1 phút | Hưng | Đóng góp chính là **cách đo** (luật ghi trước, báo kết quả âm, kiểm chứng tương đương trên Flower). |

### 2.2. Slide tối thiểu (12 slide)

1. Bài toán và câu hỏi nghiên cứu
2. Vì sao học tập trung không khả thi ở bài toán này
3. Dữ liệu: hai nguồn, 57.091 ảnh, 38 lớp
4. Chia tập và mô phỏng non-IID (Dirichlet α, 5 client)
5. Kiến trúc hệ thống: 3 đường huấn luyện, một hàm học chung
6. Giao thức và luật ghi trước (cổng thắng, mã băm)
7. **Kết quả 1**: đường cong theo α (Bảng 5.1 + Hình 5.1)
8. **Kết quả 2**: 5 thuật toán, cổng thắng, 0/8 (Bảng 5.3)
9. **Kết quả 3**: chọn mô hình triển khai (Bảng 6.2) và kiểm thử cuối (Bảng 5.6/B.4)
10. Chi phí truyền thông và lượng tử hoá int8
11. Hạn chế và việc chưa làm
12. Kết luận + đóng góp

### 2.3. Ba câu phải nói được, thuộc lòng

1. *"Đề tài dùng luật ghi trước và báo kết quả âm: 0/8 phép so thuật toán đạt cổng thắng, SCAFFOLD-BN 0/4. Mục tiêu 'vượt trội các baseline phân tán' của đề cương chưa đạt, và em nói thẳng điều đó."*
2. *"Mô hình đang chạy trên web là SCAFFOLD α = 0,1, seed 42, bản lưu vòng 40, chọn theo **nhánh (b)** của luật chọn ghi trước — không phải vì SCAFFOLD đã được chứng minh vượt FedAvg (ở α = 0,1, p_holm = 0,787)."*
3. *"Ở kiểm thử cuối trên ảnh hiện trường ngoài đồng (EXT-FINAL, 440 ảnh), mọi nhóm chỉ đạt 10–17%, thấp hơn cả mức luôn đoán lớp nhiều ảnh nhất (27,5%). Đây là hạn chế lớn nhất và là hướng làm tiếp đầu tiên của đề tài."*

---

## 3. Kế hoạch demo trực tiếp

> **Demo thực hiện hoàn toàn trên web** tại `https://datn.tranngochung.id.vn` — không thao tác dòng lệnh trước hội đồng.
> Kịch bản chi tiết từng bấm chuột, lời dẫn viết sẵn, checklist quay video và **bảng tra cứu "khi bị hỏi thì mở gì"**: **`docs/KICH_BAN_DEMO_WEB_2026-12-02.md`**.

### 3.1. Mục tiêu đồ án và demo chứng minh được gì

Đề tài trả lời **ba câu hỏi nghiên cứu** (chương 1, mục 1.2):

| # | Câu hỏi | Trả lời | Demo chứng minh được | **Không** chứng minh được |
|---|---|---|---|---|
| Q1 | FedAvg đạt gần Centralized đến mức nào? | −5,7 điểm (PlantVillage); ở mục 4.7 α=100 gần ngang, α=0,1 tách xa | Mục 4.1 + 4.7 | Toàn bộ đường cong 5 mức × 3 hạt giống (offline GPU) |
| Q2 | Học chung có hơn Local-only không? | **Có: +35 điểm** (F1 0,8832 vs 0,2707–0,3671) | **Mạnh nhất** — một ảnh cụ thể + bảng 38 nhóm × 5 client (mục 2.3, ô 0%) | Cổng thắng 0/8 (không có trên web) |
| Q3 | Giữ được độ chính xác ngoài đồng không? | **Không** (PlantDoc tụt mạnh; EXT-FINAL chỉ 10–17%) | Yếu nhất: đổi nguồn ảnh ở mục 4.1 + thẻ 3 ở mục 5.1 | EXT-FINAL 10–17% — **phải nói bằng lời** |

Câu chốt cần nói trong lúc demo: *"Video này cho thấy ba cách học khác nhau thật sự khác nhau trên cùng một ảnh và hệ thống chạy đúng. Các con số em trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định."*

### 3.2. Nguyên tắc

- **Demo chỉ chứng minh hệ thống chạy đúng**, không dùng số độ chính xác của demo để báo cáo. Nói rõ điều này trước khi chạy.
- Có **3 phương án**; luôn chuẩn bị phương án A (chắc chắn chạy được, 1 máy) và dùng B/C nếu thời gian và thiết bị cho phép.

### 3.2. Phương án chính — Web (dùng trước hội đồng)

Mở sẵn 3 tab:
- `https://datn.tranngochung.id.vn/#chan-doan` — Chẩn đoán ảnh: một ảnh, ba cách trả lời cùng lúc
- `https://datn.tranngochung.id.vn/#ket-qua` — chương 4: tab "Tổng hợp" (mục 4.1), "Ba cách nhận diện" (4.5), "Phân tán và tập trung" (4.7)
- `https://datn.tranngochung.id.vn/#flower` — Đo qua mạng: bấm "Chạy kiểm chứng ngay", xem mã băm khớp từng bit và ô "Thử cố tình sai → Bị loại"

Các nút bấm được trên web: chọn ảnh mẫu → **Chẩn đoán bằng cả 3 cách** → **Tổng hợp các mô hình** → tab con trong chương 4 → **Chạy kiểm chứng ngay** (Flower) → **Bắt đầu** (Phụ lục D).

Toàn bộ kịch bản từng bước, lời dẫn viết sẵn và checklist quay video nằm ở **`docs/KICH_BAN_DEMO_WEB_2026-12-02.md`**.

Trên máy chủ VM: `cropfed-demo` đang `active`, SSH bằng khóa `F:\khóa pem\ssh-key-2026-10-14.key` đã kiểm kết nối được (VM-OK). Cần mở rule firewall `18089-18090` cho `0.0.0.0/0` trước demo và **xoá sau demo** (chỉ khi dùng đo qua mạng thật; web demo qua localhost thì không cần).

Nếu thầy hỏi về mục 4.7 (97,69% / 96,97% → 93,93% / 46,55%), trả lời đúng khung ở mục 1.3 của tài liệu này.

### 3.3. Phương án dự phòng A — Flower trên 1 máy (không dùng trước hội đồng, chỉ khi web lỗi)

Lệnh: nhấp đúp `DEMO_FLOWER.bat` ở thư mục gốc dự án.

Diễn biến đã kiểm chạy thật tối nay:

```
Flower: 2 client, 3 vòng, seed 42, máy chủ 127.0.0.1:18089
Vòng 1: 2 client được nhận, 0 bị từ chối; cả vòng 27.36 giây; gộp 108.5 ms
  mã băm mô hình chung: trước a3937527052a  sau 73b43ae8b892
  client 0: 380 ảnh, học 26.95 giây, RTT 0.2 ms, độ lệch cập nhật 0.7743
            độ biến thiên: client khai 8.4730 / máy chủ tự tính 8.4730 -> KHỚP
            băm client gửi 19794d665b31 / máy chủ tính lại 19794d665b31 -> KHỚP
  client 1: 380 ảnh, học 26.91 giây, RTT 0.1 ms
            độ biến thiên: ... -> KHỚP
            băm client gửi b80857bead1a / máy chủ tính lại b80857bead1a -> KHỚP
...
Tổng cộng 6/6 lượt băm khớp. Mã băm mô hình cuối: 57b0b2e8b61e6847
```

Thời gian thực: **~110 giây** cho cả 3 vòng (mỗi vòng ~23–27 giây).

**Lưu ý vận hành đã gặp:** nếu chạy báo *"Sau 2 phút máy chủ chưa sẵn sàng"*, nguyên nhân gần như luôn là **cửa sổ Flower cũ còn treo và chiếm cổng 18089**. Xử lý:

```powershell
netstat -ano | findstr ":18089 " | findstr LISTENING   # lấy PID ở cột cuối
Stop-Process -Id <PID> -Force
```

Sau đó chạy lại `DEMO_FLOWER.bat`.

Câu chốt: *"Mỗi client chỉ học trên 380 ảnh của riêng mình và chỉ gửi trọng số. Máy chủ tự tính lại mã băm và so với mã băm client khai — 6/6 lượt khớp, tức trọng số đến máy chủ không sai một bit nào. Độ chính xác của lần đo này không dùng để báo cáo vì ảnh ít và vòng ít; đó là phần chứng minh hệ thống."*

### 3.4. Phương án dự phòng B — 2 laptop qua LAN (chỉ khi web lỗi và có laptop 2)

Lệnh: nhấp đúp `DO_2_MAY.bat` trên laptop 1 (đóng vai máy chủ + client 0), trên laptop 2 chạy `deploy/lan_client/CHAY_CLIENT.bat` và nhập IP của laptop 1.

- Cần **cùng wifi hoặc cùng điểm phát** (không dùng 4G khác mạng).
- Windows sẽ hỏi quyền mở tạm cổng → chọn **YES** (tự đóng sau khi đo).
- Sẽ in ra danh sách IP của máy chủ để điền vào laptop 2.
- Kết quả: bảng tốc độ mỗi client + bảng Flower. **Dòng của laptop 2 là số mạng thật**; dòng laptop 1 nằm cùng máy với máy chủ nên số mạng rất lớn — nói rõ điều này.
- Thời gian: chờ tối đa 15 phút theo kịch bản trong file.

Câu chốt: *"Hai máy là hai client thật qua mạng cục bộ. Số byte truyền trong báo cáo là đếm trong mô phỏng; phần đo này là số mạng thật, và nó chỉ chứng minh đường truyền và điều phối hoạt động."*

### 3.5. Phương án dự phòng C — Trình duyệt web (đo qua mạng thật, tùy thiết bị)

Các nút bấm được: chọn số client / số vòng → **Bắt đầu lần đo** → **Mở client trên máy này** → bấm ô **Trọng số gửi đúng** → bấm **Thử cố tình sai** (mô phỏng client độc hại, máy chủ phải phát hiện và loại).

Trên máy chủ VM: `cropfed-demo` đang `active`, SSH bằng khóa `F:\khóa pem\ssh-key-2026-10-14.key` đã kiểm kết nối được (VM-OK). Cần mở rule firewall `18089-18090` cho `0.0.0.0/0` trước demo và **xoá sau demo**.

### 3.5. Câu hỏi dự kiến trong lúc demo

| Câu hỏi | Trả lời |
|---|---|
| "Số độ chính xác này có dùng trong báo cáo không?" | "Không. Lần đo chạy CPU, ít ảnh, ít vòng, mô hình khởi từ ImageNet — chỉ chứng minh hệ thống chạy đúng. Số báo cáo là các run 40 vòng trên GPU, đo trên 4.613 ảnh kiểm định." |
| "Tại sao độ trễ 0,1 ms?" | "Vì cả máy chủ và client nằm trên cùng một máy. Muốn số mạng thật thì phải tách laptop 2 — phương án B." |
| "Có mã hóa trọng số không?" | "Không. Vì vậy cổng chỉ mở cho IP của các máy trong lúc đo. Đây cũng là hạn chế đã ghi: chưa có secure aggregation." |
| "Máy chủ có ảnh để đánh giá không?" | "Máy chủ web không có ảnh nên phần huấn luyện trên web chỉ là kiểm chứng hệ thống ở chế độ smoke. Đánh giá thật chạy offline trên 4.613 ảnh kiểm định rồi mới đưa số lên." |

---

## 4. Bộ câu hỏi dự đoán của hội đồng

Tài liệu đầy đủ 52 câu: `docs/CAU_HOI_BAO_VE_2026-10-19.md`. Dưới đây là các câu **chắc chắn sẽ bị hỏi** và cách trả lời.

### 4.1. Về kết quả âm (nhóm rủi ro cao nhất)

**"Kết quả 0/8 thì đồ án có đạt không?"**
> "Theo tài liệu yêu cầu, đề tài đạt mức **Tối thiểu**: đạt tiêu chí Đợt 1, đủ Đợt 2, đã cài và chạy FedProx, FedBN, SCAFFOLD, MOON. Chưa đạt mức Đạt vì tiêu chí Đợt 3 — vượt FedAvg có ý nghĩa thống kê ở α ≤ 0,5 — chưa đạt theo cổng ghi trước, và lượng tử hoá mới làm một phần. Chưa đạt mức Đầy đủ vì demo thiết bị thật mới ở quy mô minh hoạ 2 máy tính xách tay và mới có khung bài báo. Nhóm muốn báo cáo đúng như đo, nên em nói thẳng phần này chưa đạt."

**"Sao không thử thêm thuật toán khác / tăng số seed?"**
> "Luật ghi trước ở mục 4.4 không cho thêm hạt giống sau khi đã có kết quả, nếu thêm thì phải đặc tả lại và khoá mã băm lại từ đầu. Với 5 thuật toán ở 2 mức α, nhóm đã dùng hết 5 hạt giống trong ngân sách. Hướng tiếp theo là đánh giá lại độ ổn định của SCAFFOLD ở α = 0,1 theo một kế hoạch ghi trước mới — hiện SCAFFOLD dao động 6–8 lần giảm quá 0,02 macro-F1 giữa hai vòng liền nhau, so với 0–3 lần của FedAvg."

**"SCAFFOLD ở α = 0,5 có ý nghĩa thống kê mà, sao bảo không đạt?"**
> "Ba điều kiện của cổng phải cùng đạt: p sau Holm ≤ 0,05, chênh macro-F1 ≥ 0,02 và phần PlantDoc không giảm quá 0,02. SCAFFOLD ở α = 0,5 có p_holm = 0,044 và 5/5 hạt giống dương, nhưng chênh chỉ +0,0097 (0,97 điểm) nên dưới ngưỡng 2 điểm. Đó là lý do em nói 'có dấu hiệu nhưng chưa đủ bằng chứng', không phải 'không có khác biệt'."

### 4.2. Về độ chính xác thực địa

**"Sao trên web 96,86% mà ngoài đồng chỉ 12%?"**
> "Hai bộ số khác tập. 96,86% là trên tập kiểm định 4.613 ảnh, trong đó 4.344 ảnh PlantVillage là ảnh một lá chụp trong phòng — cùng điều kiện với dữ liệu huấn luyện. EXT-FINAL là 440 ảnh hiện trường ngoài miền, 7 lớp, và mọi nhóm chỉ đạt 10–17%, thấp hơn cả mức luôn đoán lớp nhiều ảnh nhất (Potato – Late blight, 121/440 = 27,5%). Đó là hạn chế thật của mô hình, không phải lỗi đo. Ngoài ra 24/38 lớp không có ảnh PlantDoc khi huấn luyện, và mô hình cần ảnh một lá đã cắt theo hộp bao."

**"Có thể dùng mô hình này ngoài thực địa không?"**
> "Chưa, và đây là hạn chế lớn nhất về mặt triển khai. Hướng làm tiếp: thu ảnh ngoài đồng đủ nhóm có chuyên gia duyệt, khoá một tập kiểm tra cuối mới, và huấn luyện bước phát hiện và cắt lá. Hiện nhóm mới chỉ có đường ống detector và tiêu chí chấp nhận đặt trước, chưa có checkpoint đã kiểm chứng nên chưa tích hợp vào web."

### 4.3. Về thiết kế thực nghiệm

**"Số liệu có bị nhập tay không?"**
> "Không. Mọi số đọc từ registry đã kiểm SHA-256 của checkpoint và manifest; sai một byte là web ẩn số liệu (fail-closed, không có số dự phòng). Nhóm đã chấm lại 4.613 ảnh kiểm định trên CPU: 14/14 phép so khớp tuyệt đối với số công bố, chênh lệch nếu có chỉ ở Local-only và ≤ 1 ảnh (sai số số học giữa môi trường chạy, chưa được chứng minh). Dữ liệu, phân hoạch và W0 đều khoá bằng SHA-256 trước khi chạy."

**"Có thể tái lập lại phân hoạch không?"**
> "Đây là điểm chưa làm được và đề tài đã ghi rõ: **bộ sinh phân hoạch gốc chưa nằm trong kho mã**, hiện chỉ có đặc tả và mã băm của các phân hoạch. Vì vậy nhóm kiểm được phân hoạch đang dùng có đúng bản đã khoá hay không, nhưng chưa sinh lại được phân hoạch từ đầu. Việc đưa bộ sinh phân hoạch vào kho mã nằm trong danh sách việc chưa thực hiện."

**"So sánh với Tập trung có công bằng không?"**
> "Trong giao thức cuối, học liên kết và Cục bộ đơn lẻ dùng chung bộ tối ưu (SGD, lr 0,01), chung cỡ lô 32, chung số bước (40), chung dữ liệu và chung W0 — khác biệt là do cách học chứ không phải do cấu hình. Riêng so với Tập trung AdamW, nhóm tách thêm một trần Tập trung SGD để so công bằng, và khoảng cách tới trần SGD nhỏ hơn khoảng cách tới trần AdamW ở mọi mức α. Phần chưa công bằng còn lại: công thức (lr 0,01, batch 32) được chọn trên Tập trung, chưa chỉnh riêng cho học liên kết."

### 4.4. Về triển khai

**"Học liên kết có tiết kiệm băng thông không?"**
> "Không, và đề tài nói thẳng điều đó. FedAvg 40 vòng truyền 2.510 MB, bằng 3,1 lần dung lượng 806 MB của 37.238 ảnh huấn luyện thô. Lợi ích của học liên kết là quyền riêng tư — ảnh không rời cơ sở — không phải tiết kiệm băng thông. Số byte đếm trong mô phỏng, không đo trên mạng thật."

**"5 client là 5 máy thật à?"**
> "Không, là năm phân vùng của cùng một bộ ảnh — dữ liệu phân tán mô phỏng, không phải 5 nông hộ thật. Nhóm đã kiểm chứng tương đương trên Flower: FedAvg 40 vòng khớp từng bit ở 3/3 hạt giống; bốn thuật toán chịu non-IID mới kiểm ở 5 vòng đầu, một mức α, một hạt giống, vì biến điều khiển của SCAFFOLD và mô hình cũ của MOON do mã huấn luyện giữ ở phía máy chủ. Ngoài ra nhóm đã triển khai chạy thử Flower theo chế độ triển khai trên 2 máy tính xách tay qua mạng cục bộ — quy mô minh hoạ."

**"Có bảo mật riêng tư không?"**
> "Chưa tuyệt đối. FL giữ ảnh gốc ở client, nhưng trọng số vẫn có thể bị suy luận thành viên hoặc tái tạo ảnh (gradient inversion). Muốn mạnh hơn cần secure aggregation hoặc differential privacy. Trong dự án, phần cộng đồng có tùy chọn DP (mặc định tắt) và cắt chuẩn cập nhật ở 1,0; phần học liên kết chính chưa có. Đây nằm trong danh sách việc chưa thực hiện."

### 4.5. Câu hỏi "bắt bẻ" thường gặp

| Câu hỏi | Trả lời |
|---|---|
| "Số trên web 96,86% hay 97,69% mới đúng?" | "Cả hai đúng, khác tập đo. 96,86% là trên tập kiểm định 4.613 ảnh (số chương 5); 97,69% là quét riêng ở mục 4.7 trên 13.101 ảnh. Không so trực tiếp." |
| "Vì sao chọn SCAFFOLD mà không chọn FedAvg?" | "Theo luật chọn ghi trước ở Bảng 6.2: nhánh (b) — mô hình có điểm G cao nhất trên tập kiểm định ở α = 0,1, với hạt giống và vòng ghi trước. SCAFFOLD có G = 0,9008 ± 0,0157 so với FedAvg 0,8829 ± 0,0034. Nhưng em nói rõ: ở α = 0,1 lựa chọn này chưa chứng minh SCAFFOLD vượt FedAvg có ý nghĩa thống kê (p_holm = 0,787)." |
| "Macro-F1 với Top-1 khác nhau thế nào?" | "Top-1 là tỉ lệ ảnh đoán đúng nhóm đầu tiên; Macro-F1 trung bình F1 theo từng nhóm, không để nhóm nhiều ảnh lấn át. Vì dữ liệu mất cân bằng (Orange – Haunglongbing 3.595 ảnh, Potato – healthy 108 ảnh, chênh 33 lần), báo cáo luôn đi kèm Macro-F1 và tách theo nguồn PlantVillage / PlantDoc." |
| "Số byte truyền đo thật chưa?" | "Chưa, đề tài ghi rõ đó là số đếm trong mô phỏng. Phần đo trên mạng thật chỉ là demo quy mô minh hoạ 2 laptop." |
| "Tại sao dùng MobileNetV3-Small?" | "Nhẹ, ít tham số, chạy được trên CPU và trong trình duyệt bằng onnxruntime-web (file ONNX ~6 MB), nên mỗi vòng truyền ít byte — phù hợp với học liên kết nhiều vòng và với hướng thiết bị biên ở cơ sở." |
| "Lượng tử hoá int8 có làm giảm độ chính xác không?" | "Bản int8 động chỉ lượng tử hoá lớp Linear: tệp 6,24 MB → 4,36 MB (−30%), macro-F1 đổi không quá 0,0015 khi đánh giá theo lô và không quá 0,0022 khi đánh giá từng ảnh như trên web, độ trễ CPU tương đương. Cần lưu ý lượng tử hoá động tính thang theo từng lô nên kết quả một ảnh phụ thuộc ảnh khác trong cùng lô — vì vậy web và kiểm thử cuối đánh giá từng ảnh một. Lượng tử hoá tĩnh toàn mô hình làm sụp đổ (macro-F1 0,0444 thay cho 0,9013), nên không đưa lên web." |

---

## 5. Checklist trước giờ bảo vệ

### 5.1. Tối nay (trước 22:00)

- [ ] **Diễn tập kịch bản web theo `docs/KICH_BAN_DEMO_WEB_2026-12-02.md` ít nhất 1 lần**: bấm hết các nút theo Cảnh A → E, đo thời gian thực tế của mỗi cảnh.
- [ ] Quay sẵn 1 video dự phòng 6–8 phút (Cảnh A + B + D) lúc nhiều giờ trội nhất.
- [ ] Nếu có laptop 2: chép `tmp/speedtest/goi_laptop_2.zip`, giải nén, chạy `DO_2_MAY.bat` một lần, đo thời gian thực tế.
- [ ] Mở tab sẵn: `#chan-doan`, `#ket-qua`, `#du-lieu`, `#flower`, `#ket-luan`.
- [ ] Kiểm tra web còn sống: `/api/evidence/summary` trả `available: true`, `/api/models` trả `count: 14`.
- [ ] Đăng nhập quản trị sẵn tại `/quan-tri` (để bấm được "Chạy kiểm chứng ngay" và "Bắt đầu" ở Phụ lục D).
- [ ] Đóng game/Chrome nặng, cắm sạc cả 2 laptop, tắt VPN/WARP.
- [ ] Xác nhận khóa SSH `F:\khóa pem\ssh-key-2026-10-14.key` cắm ổ F (đã kiểm: SSH VM OK, `cropfed-demo` active).
- [ ] Mở rule firewall `18089-18090` trên VM nếu dùng phương án C; **xoá sau demo**.

### 5.2. Sáng mai (trước giờ bảo vệ)

- [ ] Mở lại web, kiểm tra `#chan-doan` vẫn chẩn đoán được và `#ket-qua` vẽ được biểu đồ (không trắng).
- [ ] Đọn RAM, đóng ứng dụng nặng.
- [ ] In bản `docs/CAU_HOI_BAO_VE_2026-10-19.md` ra giấy (52 câu) — hoặc mở sẵn 2 tab.
- [ ] Chuẩn bị sẵn câu trả lời cho 3 câu chốt ở mục 2.3.
- [ ] Nhớ: nói rõ **tập đo** và **họ hạt giống** của mọi con số.

### 5.3. Trong phòng bảo vệ

- [ ] Điện thoại/laptop kết nối đúng nhánh mạng; nếu dùng phương án C, mở cổng đúng IP trước khi bắt đầu.
- [ ] Nếu demo hỏng: **chuyển ngay sang phương án dự phòng** (bảng số liệu tĩnh ở `#ket-qua`, hoặc video dự phòng đã quay). Đừng debug lâu trước hội đồng.
- [ ] Nếu bị hỏi về phần chưa làm: trả lời thẳng, kèm bằng chứng đã đo và việc cần làm tiếp — không né.

---

## 6. Danh sách việc chưa thực hiện (nói ra trước là điểm mạnh)

Theo Bảng "các việc chưa thực hiện" ở chương 5, sắp theo mức ưu tiên:

1. Đánh giá lại độ ổn định của SCAFFOLD ở α = 0,1 theo một kế hoạch ghi trước mới.
2. Học liên kết cá nhân hoá có ràng buộc giữ phần PlantDoc (FedBN cá nhân hoá tăng +0,0557 trên phân phối nhãn client nhưng PlantDoc giảm 0,0757).
3. Huấn luyện nhận biết lượng tử hoá để lượng tử hoá được nhiều lớp hơn.
4. Thu ảnh ngoài đồng có chuyên gia gán nhãn và khoá một tập kiểm tra cuối mới.
5. Bước phát hiện và cắt lá.
6. Secure aggregation hoặc differential privacy.
7. Thí nghiệm client lỗi / tấn công.
8. Đưa bộ sinh phân hoạch gốc vào kho mã; viết bản thảo bài báo.
