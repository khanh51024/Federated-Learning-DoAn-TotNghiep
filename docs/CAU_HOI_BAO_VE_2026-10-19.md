# Bộ câu hỏi chuẩn bị bảo vệ đồ án (52 câu)

Bộ câu hỏi bám theo website đồ án (5 chương báo cáo, 3 trang minh họa, phụ lục kỹ thuật) và mã nguồn hiện hành. Mọi con số thuộc
giao thức `pc_v3` (bộ kết quả `docs/pc_v3_ket_qua`, tập kiểm định 4.613 ảnh = 4.344 PlantVillage + 269 PlantDoc; tập học
37.238 ảnh chia cho 5 client theo Dirichlet α; mô hình web là hạt giống 42), lấy từ `/api/demo/evidence`, `/api/evidence/summary`
và `docs/pc_v3_ket_qua/results/`. Bản cập nhật ngày 2026-12-01 thay các số của protocol v4 cũ và khớp với báo cáo luận văn cuối cùng
(`bao-cao_datn_federated-learning_hoan-thien.pdf`). Mức độ: **[CB]** cơ bản, **[TB]** trung bình, **[NC]** nâng cao. Dòng "Trên web" chỉ trang có thể mở ra khi trả lời.

---

## A. Lý thuyết học liên kết (8 câu)

**1. [CB] Học liên kết (federated learning) là gì, khác học tập trung ở điểm nào?**
Gợi ý: mỗi client huấn luyện trên dữ liệu của mình, chỉ gửi trọng số (hoặc phần cập nhật) lên máy chủ; máy chủ gộp thành mô hình chung
rồi gửi lại. Dữ liệu thô không rời client. Học tập trung (Centralized) gom toàn bộ ảnh về một máy.
Trên web: chương 1 (sơ đồ FedAvg), chương 3 mục 3.1.

**2. [CB] Trình bày thuật toán FedAvg và công thức gộp.**
Gợi ý: bốn bước (gửi xuống → học tại chỗ E epoch → gửi lên → gộp). Công thức: w_mới = Σ_k (n_k / n) · w_k, n_k là số ảnh học của
client k. Client nhiều ảnh đóng góp nhiều hơn. Trong thí nghiệm của đề tài (α = 0,1, phân hoạch seed 42), số ảnh học của 5 client là
5.434; 7.858; 5.376; 8.495; 10.075 (tổng 37.238).
Trên web: chương 3 mục 3.2.

**3. [TB] Vì sao trọng số gộp theo n_k mà không lấy trung bình đều?**
Gợi ý: trung bình theo n_k tương đương tối ưu hàm mất mát trên toàn bộ dữ liệu khi dữ liệu IID; lấy trung bình đều sẽ để client ít ảnh
có ảnh hưởng ngang client nhiều ảnh. Đổi lại, client nhiều ảnh có thể áp đảo; ở phần học liên kết cộng đồng, trọng số bị chặn ở
n_cap = 200 ảnh để một người không chiếm cả vòng.

**4. [TB] Non-IID là gì, vì sao làm khó FedAvg?**
Gợi ý: phân bố dữ liệu khác nhau giữa các client (lệch nhãn, lệch số lượng, lệch nguồn ảnh). Mỗi client tối ưu về hướng của dữ liệu
riêng (client drift), trung bình các hướng đó lệch khỏi lời giải chung, mô hình hội tụ chậm hơn và kém hơn Centralized.
Trong dự án: 18/38 nhóm có từ 90% ảnh trở lên nằm ở một client.
Trên web: chương 2 mục 2.2, ví dụ Tomato — Bacterial spot.

**5. [TB] Phân chia Dirichlet α hoạt động thế nào? α = 0,1 nghĩa là gì?**
Gợi ý: với mỗi nhóm, rút tỉ lệ chia cho K client từ Dirichlet(α·1_K); α nhỏ thì tỉ lệ dồn về một vài client (lệch nặng), α = 100 gần
IID. Đề tài dùng α = 0,1 (lệch nặng) ở mức triển khai, có bước sửa để mỗi client đạt số ảnh tối thiểu (`_repair_min_size` trong
`src/data/dirichlet_split.py`). Bộ kết quả cuối đã chạy đủ 5 mức α ∈ {100; 10; 1; 0,5; 0,1} cho FedAvg và Local-only (họ 3 seed),
cộng hai kịch bản chỉ lệch một yếu tố (lệch số lượng, lệch nguồn ảnh). Các thuật toán chịu non-IID chạy ở α = 0,1 và α = 0,5 (họ 5 seed).

Macro-F1 trên tập kiểm định 4.613 ảnh theo α (họ 3 seed, Bảng 5.1 và A.1 của báo cáo):

| α | FedAvg | Cục bộ đơn lẻ | Chênh FedAvg − cục bộ |
|---|---|---|---|
| 100 | 0,9403 ± 0,0007 | 0,9032 ± 0,0067 | +3,71 ± 0,70 |
| 10 | 0,9420 ± 0,0033 | 0,8988 ± 0,0044 | +4,32 ± 0,75 |
| 1 | 0,9361 ± 0,0013 | 0,7638 ± 0,0015 | +17,22 ± 0,21 |
| 0,5 | 0,9343 ± 0,0044 | 0,6325 ± 0,0027 | +30,18 ± 0,17 |
| 0,1 | 0,8829 ± 0,0034 | 0,3375 ± 0,0005 | +54,54 ± 0,37 |

Hai trần Tập trung không phụ thuộc α: Tập trung AdamW 0,9622 ± 0,0009, Tập trung SGD 0,9545 ± 0,0007. Câu chốt: FedAvg gần như nằm ngang từ α = 100
tới α = 0,5 và chỉ tách ra ở α = 0,1; trong khi đó lợi ích của liên kết so với học riêng tăng dần theo mức lệch.
Trên web: chương 2, trình xem các cách chia dữ liệu.

**6. [TB] Học liên kết có bảo đảm riêng tư tuyệt đối không?**
Gợi ý: không. FL chỉ giữ ảnh gốc ở client; trọng số vẫn có thể bị tấn công suy luận thành viên hoặc tái tạo ảnh (gradient inversion).
Muốn mạnh hơn cần differential privacy, secure aggregation. Dự án chưa có secure aggregation; phần cộng đồng có tùy chọn DP (tắt
mặc định) và cắt chuẩn cập nhật ở 1,0.
Trên web: chương 5, hạn chế "Riêng tư chưa tuyệt đối".

**7. [NC] Khác nhau giữa FedAvg và FedSGD, FedProx, SCAFFOLD?**
Gợi ý: FedSGD gửi gradient mỗi bước (tốn truyền thông); FedAvg cho client học nhiều bước rồi gửi trọng số. FedProx thêm số hạng
μ/2·‖w − w_global‖² để kéo client không trôi xa; SCAFFOLD dùng biến điều khiển để hiệu chỉnh client drift; FedBN giữ lớp BatchNorm
riêng ở từng client; MOON dùng đối chiếu đặc trưng. Đề tài đã cài cả năm trong `src/federated/algorithms.py` và đã chạy thí nghiệm
5 hạt giống (42 – 46) ở α = 0,1 và α = 0,5 theo luật ghi trước: không thuật toán nào qua cổng thắng (0/8 phép so so với FedAvg),
cải tiến SCAFFOLD-BN đạt 0/4. Mô hình triển khai là SCAFFOLD (α = 0,1, seed 42) theo nhánh (b) của luật chọn. Ngoài ra, mô hình cá nhân hoá (giữ lớp
BatchNorm riêng ở từng client) là hướng của đề tài: ở α = 0,1 nó tăng độ chính xác trên phân phối nhãn của client (FedBN +0,0537 ± 0,0039 và
SCAFFOLD-BN +0,0614 ± 0,0022, đều 3/3 hạt giống dương) nhưng phần PlantDoc rơi từ 0,4758 ± 0,0186 của FedAvg xuống 0,3906 ± 0,0094 và
0,3623 ± 0,0055 — vượt ngưỡng 2 điểm nên không qua cổng thắng.

**8. [NC] BatchNorm xử lý thế nào khi gộp FedAvg?**
Gợi ý: trong `aggregate_fedavg` (`src/federated/strategy.py`), tensor số thực (weight, bias, running_mean, running_var) lấy trung bình
có trọng số; bộ đếm nguyên `num_batches_tracked` lấy giá trị cha cộng phần tăng của các client. Với non-IID, thống kê BatchNorm lệch
giữa client là một nguồn sai số đã biết (hướng khác: FedBN giữ BN cục bộ).

---

## B. Dữ liệu (7 câu)

**9. [CB] Đồ án dùng bộ dữ liệu nào? Bao nhiêu nhóm?**
Gợi ý: bản phát hành cuối dùng hai nguồn ảnh: PlantVillage (ảnh một lá chụp trong phòng, nền đơn giản) và PlantDoc (ảnh ngoài đồng, nền
phức tạp). Tổng 57.091 ảnh trong bản phát hành: 54.244 ảnh PlantVillage và 2.847 ảnh lá PlantDoc; 61 ảnh PlantVillage và 6.059 ảnh lá PlantDoc
bị loại vào vùng cách ly (không dùng để huấn luyện). 38 nhóm lá khỏe/bệnh theo nhãn PlantVillage; PlantDoc chỉ phủ 13/38 nhóm và không có nhóm
lá khỏe. Ngoài ra đề tài còn dùng ba bộ ảnh hiện trường ở bước kiểm thử cuối: FieldPlant 150 ảnh, bộ ảnh lá khoai tây 198 ảnh và Plant Pathology 2020
92 ảnh (tổng 440 ảnh, 7 nhóm, gọi là EXT-FINAL; 403 ảnh còn lại dùng để sàng lọc mô hình nghiên cứu). Nhãn ảnh ngoài đồng mới chỉ được sàng lọc bằng
công cụ AI, chưa có chuyên gia kiểm, và 5 nhóm còn dưới 100 ảnh ngoài đồng.
Trên web: chương 2 mục 2.1.

**10. [CB] Chia tập thế nào? Tập kiểm tra và tập giữ riêng khác nhau ra sao?**
Gợi ý: bản phát hành dữ liệu gồm 57.091 ảnh chia làm bốn tập: tập học 37.238 ảnh (35.123 PlantVillage + 2.115 PlantDoc) chia cho 5 client;
tập kiểm định 4.613 ảnh (4.344 PlantVillage + 269 PlantDoc) dùng cho mọi so sánh và mọi lựa chọn trong đề tài; tập hiệu chỉnh 4.225 ảnh và
tập legacy 11.015 ảnh (10.843 PlantVillage + 172 PlantDoc) chỉ dùng ở bước kiểm thử cuối. Ngoài ra có tập ngoài 843 ảnh hiện trường
(FieldPlant 150, Potato 198, Plant Pathology 2020 92) chia thành EXT-SEL 403 (dùng chọn mô hình nghiên cứu) và EXT-FINAL 440 (niêm phong,
chỉ mở một lần ở kiểm thử cuối). Lưu ý: con số "bộ thử 13.101 ảnh" ở mục 4.7 của web là một lần quét tham số riêng (đợt đầu), không phải
tập kiểm định của đề tái; hai bộ số không so trực tiếp với nhau.
Trên web: chương 2 mục 2.1 (định nghĩa), chương 4 mục 4.2.

**11. [TB] Làm sao biết không có ảnh trùng giữa tập học và tập kiểm tra (data leakage)?**
Gợi ý: bản phát hành dữ liệu chia theo cảnh chụp nên ảnh cùng một cảnh luôn nằm trong cùng một tập; mỗi ảnh có mã băm SHA-256 trong bản kê và
toàn bộ bản phát hành được khoá bằng mã băm của bản kê. Đề tài đã kiểm trùng ảnh theo mã băm byte, mã ảnh, nhóm lá và cảnh chụp trên toàn bộ
bản phát hành: 0 phần tử trùng, mọi cách chia client đều là tập con của tập học. Giới hạn đã ghi: tập legacy 11.015 ảnh (dùng ở kiểm thử cuối)
chưa nằm trong phép kiểm này, và ảnh PlantDoc được gom thành nhóm ảnh trước khi chia tập. Lưu ý: mục "Kiểm tra trùng ảnh" trên web hiện tắt với
lý do "gói này chỉ đánh giá trên tập kiểm định; mục này cần tập kiểm thử/niêm phong nên không chạy lại (quy tắc test mở một lần)".
Trên web: Phụ lục A, thẻ "Kiểm tra trùng ảnh".

**12. [TB] Tiền xử lý ảnh gồm những gì? Vì sao phải khớp giữa huấn luyện, máy chủ và trình duyệt?**
Gợi ý: đưa về 224×224 theo quy trình `canonical_v1`, chuẩn hóa theo trung bình/độ lệch ImageNet. Nếu cách resize khác nhau, đặc trưng
lệch và dự đoán đổi: đo được `createImageBitmap` của trình duyệt cho cosine tối thiểu 0,948 và đổi 2/49 dự đoán, nên dự án tự viết
resize kiểu PIL trong JavaScript, khớp từng byte, có test đối chiếu Python ↔ JS.

**13. [TB] Vì sao PlantDoc chỉ dùng ảnh đã cắt theo khung lá?**
Gợi ý: PlantDoc gốc là ảnh cả cảnh có khung bao từng lá. Mô hình học ảnh một lá nên đầu vào phải là vùng lá; bản phát hành đã cắt sẵn theo hộp bao
(nới 8% mỗi phía). Đo riêng trên các cảnh PlantDoc của tập kiểm tra và tập giữ riêng (113 + 95 cảnh, `docs/NEXT_TRAINING_PLAN.md` mục 1): với ảnh đã cắt
sẵn, FedAvg đạt 48,3% (tập kiểm tra) và 49,7% (giữ riêng); khi đưa cả khung ảnh thay vì ảnh lá, FedAvg tụt còn 29,7% và 30,4%. Tập trung tụt từ 55,1%
xuống 45,2% ở tập kiểm tra. Tức là đưa cả khung làm mất khoảng 19 – 20 điểm ở FedAvg. Đây là giới hạn trên (khung do người gán), không phải độ
chính xác ngoài thực địa. Vì vậy web yêu cầu ảnh một lá đã cắt; bộ phát hiện lá chưa được huấn luyện (chỉ có đường ống và tiêu chí chấp nhận đặt trước).
Trên web: chương 5, hạn chế "Ảnh cả cây hoặc nhiều lá làm mô hình kém đi rõ rệt".

**14. [TB] Phân bố dữ liệu 5 client trông thế nào? Có client nào thiếu hẳn nhóm bệnh không?**
Gợi ý: ở α = 0,1 (phân hoạch seed 42), mỗi client chỉ có 20 – 27 trên 38 nhóm; số ảnh lệch từ 5.376 (client 2) tới 10.075 (client 4).
Bảng 3.3 của báo cáo liệt kê đủ 5 mức α: từ 38/38/38/38/38 nhóm ở α = 100 và α = 10, xuống 23/24/20/27/24 nhóm ở α = 0,1. Ví dụ
Tomato — Bacterial spot: ở α = 0,1, một client giữ phần lớn số ảnh của nhóm này còn các client khác rất ít; ở những ô (client × nhóm)
không có ảnh, mô hình học riêng không nhận ra nhóm đó. Trên web có bảng 38 nhóm × 5 client kèm tỉ lệ nhận đúng của mô hình học riêng.
Trên web: chương 2, bảng ví dụ và mục 2.3.

**15. [NC] Dữ liệu có cân bằng không? Ảnh hưởng gì tới chỉ số?**
Gợi ý: không cân bằng giữa nhóm và giữa nguồn (PlantVillage chiếm phần lớn). Vì vậy báo cáo thêm Macro-F1 (mỗi nhóm trọng số như nhau)
và tách kết quả theo nguồn PlantVillage/PlantDoc; Macro-F1 chỉ tính trên các nhóm có ảnh kiểm tra.

---

## C. Mô hình và huấn luyện (8 câu)

**16. [CB] Dùng mô hình gì? Vì sao chọn MobileNetV3-Small?**
Gợi ý: MobileNetV3-Small, đầu ra 38 nhóm, khởi tạo từ trọng số ImageNet (pretrained, theo mã giao thức). Nhẹ, ít tham số, phù hợp truyền
trọng số nhiều vòng trong FL và chạy được trên CPU/trình duyệt (phần trích đặc trưng xuất ONNX chỉ khoảng 6 MB). Lượng tử hóa int8 có chọn
lớp (khối SE, lớp tuyến tính, pointwise nửa sau) còn 2,12 MB mà top-1 chỉ giảm 0,03–0,07 điểm; lượng tử hóa mọi lớp làm mô hình sụp đổ
(còn 10–13%) vì lớp conv đầu và các lớp depthwise nhạy với int8 (GĐ4). Lượng tử hóa int8 trong đề tài chỉ áp cho lớp Linear: tệp TorchScript giảm từ 6,24 MB xuống 4,36 MB (−30%), macro-F1 trên tập kiểm định thay đổi không quá 0,0015 khi đánh giá theo lô (không quá 0,0022 khi đánh giá từng ảnh như trên web), độ trễ CPU tương đương; lượng tử hóa tĩnh toàn mô hình làm sụp đổ (macro-F1 0,0444 thay cho 0,9013 của fp32) nên không đưa lên web.

**17. [TB] Ba cách huấn luyện được so sánh là gì và mục đích của từng cách?**
Gợi ý: Centralized (gom ảnh, mức tham chiếu), FedAvg (học liên kết, phương pháp đề xuất), Local-only (5 mô hình, mỗi client tự học,
không trao đổi). Local-only cho thấy một nơi tự học thì thiếu nhóm nào; Centralized cho thấy mức có thể đạt nếu được gom dữ liệu.
Trên web: chương 3 mục 3.1.

**18. [TB] Cấu hình huấn luyện cụ thể?**
Gợi ý (theo Bảng 4.1 của báo cáo): cùng một giao thức chung cho mọi mốc — MobileNetV3-Small từ cùng trọng số khởi tạo W0, cùng quy trình xử lý ảnh,
cùng bộ lấy mẫu 25% PlantDoc mỗi epoch, cùng tập kiểm định 4.613 ảnh, 5 client tham gia mọi vòng, mỗi vòng 1 epoch cục bộ, tổng 40 vòng,
cỡ lô 32, weight decay 0,0001, SGD không quán tính, huấn luyện số thực hỗn hợp có GradScaler. Khác nhau: Tập trung AdamW (lr 0,001, lịch giảm khi
chỉ số theo dõi ngừng cải thiện, 35 epoch, điểm đánh giá cuối = trung bình epoch 33–35), Tập trung SGD (lr 0,01, lịch cố định, 40 epoch, trung bình
epoch 38–40), Học liên kết (SGD lr 0,01, 40 vòng × 1 epoch, trung bình vòng 38–40), Cục bộ đơn lẻ (SGD lr 0,01, 40 epoch trên dữ liệu từng client,
điểm đánh giá = trung bình 5 mô hình client). Seed: họ 3 seed (42–44) cho đường cong theo α và ba dạng lệch; họ 5 seed (42–46) cho so thuật toán ở
α = 0,1 và α = 0,5; SCAFFOLD-BN chạy 3 seed. Seed 41 chỉ dùng dò siêu tham số, kết quả mang tính mô tả.

**19. [TB] Chọn checkpoint "tốt nhất" theo tiêu chí nào? Có thiên lệch không?**
Gợi ý: theo luật ghi trước ở mục 4.4, mỗi lượt chạy được tóm tắt bằng điểm đánh giá cuối = trung bình 3 vòng hoặc 3 epoch cuối (Tập trung AdamW:
epoch 33–35; Tập trung SGD: epoch 38–40; học liên kết: vòng 38–40; cục bộ đơn lẻ: trung bình 5 client ở epoch 38–40). Ngoài ra đề tài còn dùng
bản lưu mô hình cuối (tham số ở vòng 40 / epoch 35), đây là bản đưa vào kiểm thử cuối và lên web. Vì là hai thời điểm đo khác nhau nên số của điểm đánh giá
cuối và số của bản lưu mô hình cuối không được trừ cho nhau. Mọi lựa chọn đều dựa trên tập kiểm định, nên số trên tập này có thể đẹp hơn thực tế; đây là
hạn chế đã ghi ở chương 5.
Trên web: chương 4 mục 4.2 và 4.4, chương 5 hạn chế về tập kiểm định.

**20. [NC] So sánh Centralized và FedAvg có công bằng không?**
Gợi ý: trong giao thức cuối, học liên kết và Cục bộ đơn lẻ dùng cùng bộ tối ưu (SGD, lr 0,01), cùng cỡ lô 32, cùng số bước (40), cùng dữ liệu và
cùng W0, nên khác biệt do cách học chứ không phải do cấu hình. Riêng so với Tập trung AdamW thì đề tài đã tách thêm một trần Tập trung SGD để so
công bằng với FedAvg (SGD + cùng lr 0,01), và khoảng cách tới trần SGD nhỏ hơn khoảng cách tới trần AdamW ở mọi mức α. Phần chưa công bằng còn lại:
công thức (lr 0,01, batch 32) được chọn trên Tập trung, chưa chỉnh riêng cho học liên kết; giả thuyết lr lớn làm client trôi xa nhau khi dữ liệu lệch nhãn
chưa được kiểm chứng. Cần thử lr nhỏ hơn và số epoch cục bộ khác.
Trên web: chương 3 mục 3.3, chương 4 mục 4.1 và 4.2, chương 5 mục 5.1.

**21. [TB] Hàm mất mát và vì sao dùng nó?**
Gợi ý: cross-entropy cho phân loại đa lớp; mô hình xuất logit, softmax ra xác suất. Lưu ý: loss là hàm mục tiêu, khác độ trễ mạng;
xác suất của một ảnh không phải độ chính xác của mô hình.

**22. [NC] Làm sao chắc phép gộp FedAvg trong mã đúng toán?**
Gợi ý: unit test độc lập `tests/test_fedavg.py` (ví dụ (100·1 + 300·3)/400 = 2,5, và tensor 4D), kiểm tra khóa/shape/hữu hạn trước khi
gộp, mã băm SHA-256 mô hình mỗi vòng; ở phiên Flower, mô hình chung của vòng trước là mô hình cha của vòng sau (chuỗi mã băm khớp).

**23. [NC] Huấn luyện một client trong FL mất bao lâu, truyền bao nhiêu dữ liệu mỗi vòng?**
Gợi ý: mỗi lượt gửi là toàn bộ trọng số MobileNetV3-Small dạng float32, 6.275.944 byte (6,28 MB). Theo công thức (2.12) của báo cáo,
một vòng với 5 client và hai chiều truyền 62,76 MB, nên FedAvg 40 vòng truyền 2.510 MB — bằng 3,1 lần dung lượng 806 MB của 37.238 ảnh
huấn luyện thô. SCAFFOLD gửi thêm biến điều khiển 6.227.224 byte mỗi client mỗi vòng mỗi chiều, nên 40 vòng truyền 5.001 MB. Số byte được
đếm trong mô phỏng, không đo trên mạng thật. Kết luận quan trọng: lợi ích của học liên kết là quyền riêng tư, không phải tiết kiệm băng thông.
Gửi cập nhật fp16 ở chiều tải lên giảm gói tải lên còn 50% và một vòng hai chiều còn 47,07 MB, gần như không đổi kết quả (macro-F1
0,8825 ± 0,0037, thay đổi −0,0005 ± 0,0017 so với fp32). Phần cộng đồng chỉ gửi lớp cuối 155.800 byte (khoảng 156 KB) nên nhẹ hơn khoảng 40 lần.
Trên web: chương 5 mục 5.4, Phụ lục D.
Trên web: Phụ lục D, "Nhật ký chi tiết từng client".

---

## D. Đánh giá và kết quả (9 câu)

**24. [CB] Kết quả chính là gì?**
Gợi ý (hạt giống 42, tập kiểm định 4.613 ảnh): PlantVillage (4.344 ảnh) Top-1: Centralized 99,49%, FedAvg 93,85%, Local-only 45,3%–57,7%.
PlantDoc (269 ảnh) Top-1: Centralized 54,28%, FedAvg 47,58%, Local-only 21,2%–27,9%. Top-1 toàn tập: Centralized 96,86%, FedAvg 91,16%,
Local-only 44,1%–55,8%. Macro-F1 toàn tập: Centralized 0,9629, FedAvg 0,8832.
Trung bình 3 hạt giống theo α (macro-F1): Tập trung AdamW 0,9622 ± 0,0009; Tập trung SGD 0,9545 ± 0,0007; FedAvg 0,9403 ± 0,0007 (α = 100) →
0,8829 ± 0,0034 (α = 0,1). Khoảng cách tới trần AdamW: 2,02 – 2,79 điểm phần trăm ở α từ 100 tới 0,5, và 7,93 điểm ở α = 0,1; tới trần SGD:
1,25 – 2,02 và 7,16 điểm. Mô hình triển khai là SCAFFOLD α = 0,1: trung bình 3 hạt giống macro-F1 0,9008 ± 0,0157 (Bảng 6.2); bản đang chạy trên web là hạt giống 42,
vòng 40, macro-F1 0,9013 (Bảng 5.5).

Trên web: chương 1 mục 1.3, chương 4 mục 4.1, chương 5 mục 5.1 và 5.3.

**25. [CB] Top-1, Macro-F1, "đúng loại cây" khác nhau thế nào?**
Gợi ý: Top-1 là tỉ lệ ảnh mà lựa chọn đầu tiên đúng nhóm. Macro-F1 trung bình F1 theo nhóm, không bị nhóm nhiều ảnh lấn át. "Đúng loại cây" tính cả
khi đúng cây sai bệnh, nên luôn lớn hơn Top-1. Vì dữ liệu mất cân bằng mạnh giữa các lớp (Orange – Haunglongbing có 3.595 ảnh, Potato – healthy
chỉ 108 ảnh, chênh 33 lần), báo cáo luôn đi kèm Macro-F1 và tách kết quả theo nguồn PlantVillage / PlantDoc; Macro-F1 chỉ tính trên các nhóm có
ảnh kiểm tra. Trên web có bảng "đúng loại cây" cho từng mô hình.
Trên web: chương 2 mục 2.5, chương 4 bảng kết quả.

**26. [TB] Ba câu hỏi nghiên cứu được trả lời thế nào?**
Gợi ý: trên tập kiểm định 4.613 ảnh, họ 3 seed, macro-F1: (1) FedAvg tiệm cận Tập trung từ α = 100 tới α = 0,5 — khoảng cách tới trần AdamW chỉ
2,02 – 2,79 điểm phần trăm — rồi mới tách xa ở α = 0,1 (7,93 điểm); lợi ích của liên kết so với cục bộ đơn lẻ thì tăng dần khi dữ liệu càng lệch
(+3,71 điểm ở α = 100 lên +54,54 điểm ở α = 0,1). (2) Ba dạng lệch: lệch nhãn là dạng gây hại chính; lệch số lượng và lệch nguồn ảnh gần như không
làm FedAvg suy giảm thêm so với trường hợp gần đồng nhất (độ lệch nhãn JS ≤ 0,00023 và ≤ 0,00007). (3) Nguyên nhân suy giảm: trôi cục bộ tăng rõ theo
mức lệch (cosin giữa cập nhật của client và của mô hình toàn cục giảm từ 0,909 ± 0,001 ở α = 100 xuống 0,615 ± 0,003 ở α = 0,1), cộng thêm
lệch thống kê BatchNorm và thiếu lớp ở client.
Trên web: chương 5 mục 5.1, 5.2 và 5.3.4.

**27. [TB] Kết quả trên tập giữ riêng có khác tập kiểm tra không?**
Gợi ý: bước kiểm thử cuối chạy một lần, sau khi mọi lựa chọn đã chốt trên tập kiểm định, và không làm đổi lựa chọn — kết quả có tính mô tả. Bốn tập
dùng ở bước này: PD-172 (172 ảnh PlantDoc của tập legacy), PD-463 (PD-172 + 291 ảnh PlantDoc của tập hiệu chỉnh), PlantVillage legacy (10.843 ảnh),
và EXT-FINAL (440 ảnh, 7 lớp, ảnh hiện trường từ FieldPlant 150, Potato 198, Plant Pathology 2020 92). Ba tập đầu là tập legacy đã dùng 3 lần trong các
vòng đánh giá trước; chỉ EXT-FINAL là niêm phong, mở một lần. Kết quả: trên PlantVillage legacy mọi nhóm đạt từ 0,940 trở lên, còn trên hai tập PlantDoc chỉ
từ 0,438 tới 0,551. Lưu ý: số "13.101 ảnh" ở mục 4.7 của web là lần quét tham số riêng, không phải tập kiểm thử cuối.
Trên web: chương 3 mục 3.4, chương 5 mục 5.7.


**28. [TB] Khoảng tin cậy 95% tính thế nào? Vì sao "bootstrap theo cụm"?**
Gợi ý: trong đề tài, khoảng tin cậy 95% được dùng ở hai dạng. (1) Bootstrap theo cụm (cảnh chụp / nhóm lá) để ước lượng độ dao động của độ chính xác trên
tập kiểm định và tập legacy; lý do theo cụm vì nhiều ảnh PlantDoc cùng một cảnh chụp và nhiều ảnh PlantVillage cùng một lá không độc lập. (2) Khoảng tin cậy
Wilson cho độ chính xác trên EXT-FINAL ở kiểm thử cuối, tính với 440 ảnh tại độ chính xác trung bình của nhóm nên không gồm dao động giữa các seed —
ví dụ SCAFFOLD α = 0,1: 0,122 ± 0,012, khoảng Wilson [0,094; 0,156]. Lưu ý khi trả lời: mỗi bảng ghi rõ số seed, và số của họ 3 seed không đặt chung cột
hay cùng một phép trừ với số của họ 5 seed.
Trên web: chương 4 mục 4.4, chương 5 bảng 5.6.

**29. [NC] Chênh lệch Centralized − FedAvg có ý nghĩa thống kê không?**
Gợi ý: đề tài dùng kiểm định ghép cặp một phía theo seed (công thức 2.17) cho so thuật toán, và McNemar cho so mô hình trên ảnh. Trên tập kiểm định 269 ảnh
PlantDoc, McNemar giữa Tập trung AdamW và Tập trung SGD so với FedAvg α = 100 (6 phép) không bác bỏ H0 sau Holm (min p_holm 0,135) — tức là **không
kết luận là "không có khác biết"**, chỉ là chưa đủ bằng chứng. Với cổng thắng ghi trước ở mục 4.4, điều kiện thắng là p sau Holm ≤ 0,05, chênh
macro-F1 ≥ 0,02 và độ chính xác phần PlantDoc không giảm quá 0,02; kết quả 0/8 phép so so với FedAvg đạt (cải tiến SCAFFOLD-BN 0/4). Ở α = 0,5,
SCAFFOLD vượt FedAvg có ý nghĩa sau Holm (p_holm 0,044; 5/5 seed dương) nhưng hiệu ứng chỉ +0,0097 nên dưới ngưỡng; ở α = 0,1, SCAFFOLD có
+0,0148 ± 0,0254 (4/5 seed dương) nhưng p_holm 0,787.
Trên web: chương 4 mục 4.4, chương 5 mục 5.3.2 và bảng 5.3.


**30. [TB] Mô hình hay nhầm những nhóm nào? Vì sao?**
Gợi ý: cặp nhầm lớn nhất của FedAvg ở α = 0,1 là Grape – Black rot → Grape – Esca (Black Measles): 154 ảnh, tức 50,3% số ảnh của lớp này khi cộng
qua 3 seed (báo cáo chương 5, Hình 5.8). Trên web, bảng chấm lại ở hạt giống 42 cho Grape – Black rot → Grape – Esca 52 ảnh; Tomato – Target Spot →
Tomato – Spider mites 16 ảnh; Tomato – Bacterial spot → Tomato – Early blight 16 ảnh; Tomato – Early blight → Tomato – Late blight 15 ảnh; Corn – Gray
leaf spot → Corn – Northern leaf blight 14 ảnh. Cặp nhầm lớn nhất của Tập trung AdamW và của FedAvg ở α = 100 là Tomato – Bacterial spot →
Tomato – Septoria leaf spot, chỉ chiếm 7,3% và 6,4% số ảnh của lớp. Trên PlantDoc: Tomato – mosaic virus → Tomato – Leaf Mold
13 ảnh, Tomato – Bacterial spot → Tomato – Septoria leaf spot 12 ảnh, Tomato – mosaic virus → Tomato – Bacterial spot 7 ảnh. Với Tập trung AdamW, cặp
nhầm lớn nhất là Tomato – Bacterial spot → Tomato – Septoria leaf spot (36 ảnh, 6,4% số ảnh của lớp). Nguyên nhân: chủ yếu là các bệnh có vết lá giống nhau
và do thiếu lớp ở client khi dữ liệu lệch nhãn mạnh — ở α = 0,1, lớp Grape – Black rot bị nhận thành Grape – Esca ở 50,3% số ảnh của lớp (cộng 3 seed),
đây là dấu hiệu thiếu lớp.
Trên web: chương 4 mục 4.3 (bảng theo nhóm, ma trận nhầm lẫn), chương 5 mục 5.3.4 và hình 5.8.

**31. [NC] Hiệu chuẩn xác suất (calibration) là gì? Kết quả?**
Gợi ý: mô hình báo chắc 90% thì phải đúng khoảng 90%; đo bằng ECE (15 khoảng). Temperature scaling chia logit cho nhiệt độ T học trên tập hiệu chuẩn riêng,
không đổi dự đoán, chỉ đổi xác suất. Lưu ý quan trọng cho câu trả lời: trong gói kết quả hiện tại (pc_v3) **tập hiệu chuẩn không được dùng**, nên nhiệt độ
T là null và xác suất hiển thị là softmax thô — web nói rõ điều này thay vì hiện số giả. Kết quả đo ở lần trước: trên PlantVillage hiệu chuẩn có ích
(ECE FedAvg 0,227 → 0,026; Centralized 0,106 → 0,014) nhưng trên PlantDoc lại làm xấu đi (FedAvg 0,077 → 0,245; Centralized 0,094 → 0,214); nguyên nhân
chưa kiểm chứng, giả thuyết là tập hiệu chuẩn chủ yếu là ảnh cùng nguồn nên nhiệt độ không chuyển sang ảnh ngoài đồng. Mô hình còn "tự tin sai" ở ảnh
ngoài đồng: 47 ảnh PlantDoc bị đoán sai với độ tin cậy ≥ 0,9 (mô hình FedAvg).
Trên web: chương 4 mục 4.4, trang Kết quả mục hiệu chuẩn.

**32. [TB] Số liệu trên web có đáng tin, có bị nhập tay không?**
Gợi ý: mọi số đọc từ registry đã kiểm SHA-256 của checkpoint và manifest; sai một byte là web ẩn số liệu (fail-closed, không có số dự phòng).
Trong gói pc_v3 đã chấm lại 4.613 ảnh kiểm định trên CPU: 14/14 phép so khớp tuyệt đối với số công bố (bao gồm Centralized và FedAvg khớp tuyệt đối);
chênh lệch nếu có chỉ ở Local-only và ≤ 1 ảnh, mỗi chênh đều có ảnh ứng viên với độ lệch top-1/top-2 rất nhỏ (< 0,01), phù hợp với sai số số học giữa
môi trường chạy (chưa được chứng minh). Ngoài ra dữ liệu, phân hoạch và W0 đều được khoá bằng mã băm SHA-256 trước khi chạy.
Trên web: Phụ lục A, B.


---

## E. Điểm yếu và hạn chế (7 câu)

**33. [CB] Hạn chế lớn nhất của nghiên cứu?**
Gợi ý (theo bảng "các việc chưa thực hiện" ở chương 5): (1) **Nghiệm thu Đợt 3 chưa đạt** — không thuật toán nào qua cổng thắng ghi trước (0/8); SCAFFOLD-BN 0/4.
(2) **Mô hình không tổng quát hoá tốt ra ảnh hiện trường**: ở kiểm thử cuối, độ chính xác trên EXT-FINAL (440 ảnh, 7 lớp) của mọi nhóm từ 3 seed trở lên nằm
trong khoảng 0,10 – 0,17, thấp hơn mức luôn đoán lớp nhiều ảnh nhất (0,275) — tức là thấp hơn cả baseline ngây thơ. (3) 24/38 lớp không có ảnh PlantDoc khi
huấn luyện. (4) **SCAFFOLD ở α = 0,1 dao động mạnh**: 6 – 8 lần macro-F1 giảm quá 0,02 giữa hai vòng liền nhau so với 0 – 3 lần của FedAvg; độ ổn định này
chưa được đánh giá với nhiều seed hơn vì luật không cho thêm seed sau khi đã có kết quả. (5) Flower mới chỉ kiểm chứng tương đương: FedAvg 40 vòng 3 seed
bit-exact, bốn thuật toán mới kiểm 5 vòng đầu một mức α một seed; demo trên 2 máy tính xách tay là quy mô minh họa. (6) Chưa có huấn luyện nhận biết lượng tử hoá,
chưa đo trên thiết bị biên, chưa có secure aggregation / DP. (7) Một số phép đo chỉ có 1 seed. (8) Bộ sinh phân hoạch gốc chưa nằm trong kho mã.
Về mức đánh giá: theo tài liệu yêu cầu, đề tài **đạt mức Tối thiểu** (đạt tiêu chí Đợt 1, đủ Đợt 2, đã cài FedProx và FedBN); chưa đạt mức Đạt vì Đợt 3 chưa
đạt và lượng tử hoá mới làm một phần; chưa đạt mức Đầy đủ vì demo mới ở quy mô minh họa và mới có khung bài báo.
Trên web: chương 5 mục 5.7 và bảng các việc chưa thực hiện.

**34. [TB] Chỉ có ba hạt giống và một mức α, vậy kết luận chắc đến đâu?**
Gợi ý: trong đề tài cuối đã có hai họ seed: họ 3 seed (42 – 44) cho đường cong theo α và ba dạng lệch, họ 5 seed (42 – 46) cho so thuật toán ở α = 0,1 và
α = 0,5; SCAFFOLD-BN chạy 3 seed. Độ lệch chuẩn nhỏ ở các mốc (macro-F1: Tập trung AdamW ± 0,0009, Tập trung SGD ± 0,0007, FedAvg α = 0,1 ± 0,0034),
nên chênh giữa các mốc không phải do may rủi hạt giống. Hạn chế còn lại: các hạt giống chỉ đổi khởi tỉnh và thứ tự dữ liệu, còn cách chia client giữ nguyên
(phân hoạch seed 42); khoảng tin cậy ở kiểm thử cuối không gồm dao động giữa các seed; và vì luật ghi trước không cho thêm seed sau khi đã có kết quả nên
độ ổn định của SCAFFOLD ở α = 0,1 chưa được đánh giá với nhiều seed hơn.
Trên web: chương 4 mục 4.2 và 4.4, chương 5 bảng 5.1 và 5.3.

**35. [TB] 5 client là thật hay giả lập?**
Gợi ý: giả lập — năm phân vùng của cùng một bộ ảnh, không phải năm nông hộ hay năm cơ sở thật. Các lượt chính (40 vòng × 5 client) chạy mô phỏng trong
một tiến trình trên GPU thuê. Đề tài đã kiểm chứng tương đương trên Flower: FedAvg 40 vòng khớp từng bit ở 3/3 seed; bốn thuật toán chịu non-IID mới
kiểm ở 5 vòng đầu, một mức α, một seed (vì biến điều khiển của SCAFFOLD và mô hình cũ của MOON do mã huấn luyện giữ ở phía máy chủ). Ngoài ra nhóm đã
triển khai chạy thử Flower theo chế độ triển khai (một SuperLink, mỗi client một SuperNode) trên 2 máy tính xách tay qua mạng cục bộ, FedAvg và FedProx,
5 vòng, 258 ảnh huấn luyện, đánh giá trên 114 ảnh — quy mô minh họa. Số byte truyền trong báo cáo được đếm trong mô phỏng, không đo trên mạng thật.
Trên web: chương 6 mục 6.2 và 6.6.

**36. [TB] Mô hình có dùng ngoài thực địa được không?**
Gợi ý: chưa, và đây là hạn chế lớn nhất về mặt triển khai. Bằng chứng cụ thể: (1) Ở kiểm thử cuối trên EXT-FINAL (440 ảnh hiện trường, 7 lớp), độ chính xác
của mọi nhóm từ 3 seed trở lên chỉ 0,10 – 0,17, thấp hơn cả mức luôn đoán lớp nhiều ảnh nhất (0,275) và cả cận trên khoảng tin cậy Wilson (lớn nhất
0,201). Khi chỉ chọn trong 7 lớp có mặt thì độ chính xác là 0,33 – 0,43, tức vẫn sai nhiều. (2) 24/38 lớp không có ảnh PlantDoc khi huấn luyện; phần PlantDoc
yếu ở mọi mốc kể cả trần Tập trung (macro-F1 phần PlantDoc của Tập trung AdamW chỉ 0,5248 ± 0,0198). (3) Mô hình cần ảnh một lá đã cắt theo hộp bao; bộ phát hiện
và cắt lá chưa được huấn luyện; chưa có ảnh tự chụp ngoài đồng có chuyên gia gán nhãn. Hướng đi: thu ảnh ngoài đồng đủ nhóm có chuyên gia duyệt, khóa trước một
tập kiểm tra cuối, và xây bước phát hiện lá.
Trên web: chương 5 mục 5.7 và bảng các việc chưa thực hiện.


**37. [NC] Máy chủ web có thật sự huấn luyện không? Vì sao độ chính xác phiên chạy thử chỉ 1/38?**
Gợi ý: có tính toán thật (Centralized dùng gần 10 lõi CPU; Flower sinh 6 tiến trình Python trao đổi trọng số qua gRPC, mỗi vòng có mã
băm mô hình mới) nhưng máy chủ không có bộ ảnh nên học trên ảnh nhiễu ngẫu nhiên ở chế độ smoke; tham số học được chỉ đổi 0,002–0,007%,
độ chính xác 1/38 đúng kỳ vọng. Mục tiêu phần này là kiểm chứng hệ thống, không đo độ chính xác.
Trên web: Phụ lục D.

**38. [NC] Nguồn gốc các checkpoint đã được kiểm chứng đầy đủ chưa?**
Gợi ý: trong gói pc_v3 đang dùng: toàn bộ checkpoint, manifest và bản phát hành dữ liệu đều được khoá bằng SHA-256; mỗi lượt chạy lưu cấu hình đầy đủ,
seed, mã băm mã nguồn và nhật ký từng vòng; đặc tả của từng thí nghiệm (luật, ngưỡng, danh sách lượt chạy) được ghi trước khi chạy và khoá bằng mã băm,
nên kiểm được luật đã ghi trước khi có kết quả. Chấm lại 4.613 ảnh kiểm định trên CPU cho 14/14 phép so khớp tuyệt đối với số công bố; chênh lệch nếu có
chỉ ở Local-only và ≤ 1 ảnh, đều là sai số số học giữa môi trường chạy (chưa được chứng minh). Điều chưa làm được: **bộ sinh phân hoạch gốc chưa nằm trong
kho mã** (chỉ có đặc tả và mã băm của phân hoạch), nên chưa sinh lại được phân hoạch từ đầu; và việc từng bước huấn luyện đã dùng đúng split được ràng buộc
qua metadata của checkpoint chứ không phải bằng cách chạy lại.
Trên web: Phụ lục B, C, và mục 4.5 của báo cáo (Tái lập).

**39. [NC] Có thử client lỗi hoặc client tấn công (poisoning) chưa?**
Gợi ý: có cơ chế kiểm bản cập nhật (khóa/shape/hữu hạn, mã băm cha, ngưỡng chuẩn L2 tùy chọn, chế độ chỉ ghi nhận hoặc loại bỏ) và ở
phần cộng đồng có cắt chuẩn, cổng chấp nhận; e2e đã thử một head "đầu độc" chuẩn 380 bị cắt về 1,0. Chưa có thí nghiệm đo độ chính xác
khi có tấn công, nên chưa kết luận về độ bền.

---

## F. Website, máy chủ và triển khai (8 câu)

**40. [CB] Kiến trúc website gồm những thành phần nào?**
Gợi ý: backend FastAPI (routers: suy luận, giám sát, huấn luyện, học liên kết cộng đồng; services: registry mô hình, Grad-CAM, bằng
chứng), một tiến trình uvicorn sau nginx (HTTPS); frontend HTML + ES module thuần, không bước build, router theo hash, tải lười từng
trang; Chart.js 4.4.1 và onnxruntime-web 1.20.1 tự host. Lưu trữ cộng đồng bằng SQLite.

**41. [TB] Vì sao uvicorn chỉ chạy một worker?**
Gợi ý: trạng thái vòng học cộng đồng, khóa "một tác vụ huấn luyện một lúc" và trạng thái phiên Flower nằm trong bộ nhớ tiến trình;
nhiều worker sẽ có nhiều bản trạng thái lệch nhau. Đủ cho quy mô lớp học; muốn mở rộng phải đưa trạng thái ra ngoài (Redis, cơ sở dữ
liệu) và tách huấn luyện ra hàng đợi.

**42. [TB] Trang chẩn đoán xử lý một ảnh như thế nào?**
Gợi ý: trình duyệt thu nhỏ ảnh, gửi một yêu cầu `/api/inference/all`; máy chủ tiền xử lý `canonical_v1`, chạy 7 mô hình, trả dự đoán,
xác suất gốc và đã hiệu chuẩn, số ảnh nhóm đó mỗi mô hình đã học, tùy chọn Grad-CAM (độ phân giải gốc 7×7). Ảnh tải lên tối đa 10 MB.
Trên web: Demo · Chẩn đoán ảnh.

**43. [TB] Grad-CAM cho biết gì và không cho biết gì?**
Gợi ý: vùng ảnh ảnh hưởng mạnh tới nhóm mà mô hình chọn (gradient của lớp đó theo bản đồ đặc trưng cuối). Là gợi ý trực quan độ phân
giải thấp, không phải bằng chứng nhân quả; dùng để phát hiện mô hình nhìn vào nền thay vì vết bệnh.

**44. [TB] Bảo mật website: ai được huấn luyện trên máy chủ? Chống lạm dụng thế nào?**
Gợi ý: ba API huấn luyện đòi đăng nhập quản trị (Basic/Bearer, giới hạn số lần sai); một tác vụ một lúc; trần tham số (10 epoch, 10
vòng, 3 epoch cục bộ, 900 giây, 6 lần khởi chạy mỗi 10 phút); kiểm RAM trống (500 MB cho tác vụ trong tiến trình, 1.400 MB cho Flower);
Flower chỉ nghe 127.0.0.1. Trang có CSP chặt (không `unsafe-inline`), nạp checkpoint bằng `weights_only=True`.

**45. [TB] Triển khai ở đâu, cập nhật phiên bản và quay lui thế nào?**
Gợi ý: VM Oracle Cloud (Ubuntu, 64 GB RAM, chỉ CPU), dịch vụ systemd `cropfed-demo`, nginx dùng chung với site khác. Phát hành bằng thư
mục mới (`cp -a` bản đang chạy, thay mã bằng `git archive`, dựng lại registry), chạy thử ở cổng phụ 8099 với bí mật tạm, rồi mới đổi
unit; quay lui bằng cách chép lại unit sao lưu (`docs/SERVER_DEPLOY_20261005.md`).

**46. [TB] Kiểm thử phần mềm gồm những gì?**
Gợi ý: pytest hơn 600 test (số chính xác và thời điểm chạy ở `artifacts/final_acceptance.json`: toán FedAvg, phân chia dữ liệu,
registry/mã băm, API, giao diện tĩnh, CSP, học liên kết cộng đồng, các phiên Flower nhiều tiến trình); kịch bản
trình duyệt thật bằng Playwright (`e2e_community.py` 52 kiểm tra, `e2e_community_ux.py`, `e2e_training.py`), quét CSP trên Chromium,
Firefox, WebKit, kiểm tra trợ năng axe và thao tác bàn phím (`ui_audit.py`).

**47. [NC] Website hoạt động khi không có Internet không? Khi thiếu mô hình thì sao?**
Gợi ý: có, phông chữ và thư viện tự host, không gọi CDN. Thiếu hoặc sai mã băm artifact thì từng phần tắt kèm lý do (fail-closed),
không hiển thị số nửa vời; trang chủ vẫn mở được.

---

## G. Học liên kết cộng đồng từ trình duyệt (5 câu)

**48. [TB] Người dùng tham gia học liên kết từ trình duyệt như thế nào?**
Gợi ý: nhận mã từ người tổ chức, tham gia, thêm ít nhất 5 ảnh lá và tự gán nhóm, huấn luyện trên máy (Web Worker), gửi trọng số. Máy
chủ gộp theo FedAvg khi đủ K người (cấu hình hiện tại: 3, tối thiểu 2 khi hết giờ vòng; quản trị viên đổi được); mỗi mã gửi tối đa một lần mỗi vòng để chống một người
chiếm cả vòng.
Trên web: Demo · Học liên kết, trang `/quan-tri`.

**49. [NC] Vì sao trình duyệt chỉ huấn luyện lớp cuối?**
Gợi ý: phần trích đặc trưng (MobileNetV3-Small + classifier[0..1] của mô hình FedAvg đang phục vụ trên web, gói pc_v3) đóng băng, chạy bằng
onnxruntime-web ra vector 1024 chiều; chỉ `classifier.3` (38 × 1024 + 38 = 38.950 tham số, 155.800 byte) được học bằng softmax regression (3 epoch, lr 0,01,
batch 16). File ONNX dùng ở máy chủ có SHA-256 `a4a57efb…` và được kiểm lại mỗi lần khởi động; bộ đặc trưng kiểm tra (4.613 ảnh, float16, khoảng 9,5 MB)
cũng được kiểm mã băm.
Lý do: trình duyệt yếu (8–21 ms/ảnh trên máy bàn), truyền nhẹ (156 KB so với cỡ vài MB cả mạng), ít rủi ro phá mô hình. Đây là
federated fine-tuning lớp cuối, không phải huấn luyện lại toàn mạng.

**50. [NC] Máy chủ không có ảnh, vậy kiểm tra một vòng gộp có tốt lên hay không bằng cách nào?**
Gợi ý: trích sẵn đặc trưng của toàn bộ ảnh kiểm tra (float16, khoảng 9,5 MB) bằng đúng tệp ONNX trình duyệt dùng; đánh giá head ứng viên
chỉ là một phép nhân ma trận. Cổng từ chối nếu độ chính xác tổng giảm quá 0,5 điểm, macro-recall giảm quá ngưỡng hoặc độ chính xác
PlantDoc giảm quá 2 điểm. Ví dụ đã gặp ở đợt thử trước (nền FedAvg cũ): một người gửi 5 ảnh của 2 nhóm làm độ
chính xác giảm 90,4% → 84,8%, vòng bị từ chối, mô hình cũ giữ nguyên. Số đo của cổng trên nền hiện hành (gói pc_v3) nằm ở
`artifacts/community_fl/community_manifest.json` và `artifacts/community_fl/state/`.

**51. [NC] Rủi ro nhãn sai hoặc người tham gia phá hoại?**
Gợi ý: nhãn do người dùng tự gán, chưa có chuyên gia kiểm. Phòng thủ: kiểm độ dài/hữu hạn/mã băm cha, đủ số ảnh tối thiểu, tổng nhãn
khớp số ảnh, cắt chuẩn cập nhật ở 1,0, chặn trọng số mỗi người ở 200 ảnh, cổng chấp nhận, hạn mức theo IP và người tham gia, khôi phục
phiên bản. Mô hình cộng đồng tách khỏi 7 mô hình đã kiểm hash và không dùng làm số liệu khoa học.

---

## H. Mở rộng (1 câu tổng hợp)

**52. [NC] Nếu có thêm thời gian, em sẽ làm gì trước?**
Gợi ý: trong đề tài cuối, nhiều việc trong danh sách này **đã làm xong**, nên câu trả lời phải phản ánh hiện trạng thật: (1) Đường cong theo α đã có đủ 5 mức α cho
FedAvg và Local-only (họ 3 seed), cộng hai kịch bản lệch số lượng và lệch nguồn ảnh; kiểm chứng tương đương trên Flower đã có (FedAvg 40 vòng, 3/3 seed
bit-exact) và demo trên 2 máy đã chạy. (2) FedProx, FedBN, SCAFFOLD, MOON đã chạy 5 hạt giống ở α = 0,1 và α = 0,5; cải tiến SCAFFOLD-BN đã chạy 3 seed. (3) Nén
fp16 ở chiều tải lên đã đo (một vòng còn 47,07 MB, macro-F1 đổi −0,0005); int8 động chỉ lớp Linear đã đưa lên web. Phần **còn lại theo thứ tự ưu tiên**: (a) đánh giá
lại độ ổn định của SCAFFOLD ở α = 0,1 theo một kế hoạch ghi trước mới (hiện dao động 6 – 8 lần giảm > 0,02 macro-F1 giữa hai vòng liền nhau); (b) thử cách cá nhân
hoá có ràng buộc giữ phần PlantDoc (FedBN cá nhân hoá tăng +0,0557 trên phân phối nhãn client nhưng PlantDoc giảm 0,0757); (c) huấn luyện nhận biết lượng tử hoá để
lượng tử hoá được nhiều lớp hơn; (d) thu ảnh ngoài đồng có chuyên gia gán nhãn và khóa một tập kiểm tra cuối mới; (e) bước phát hiện và cắt lá; (f) secure aggregation
hoặc DP; (g) thí nghiệm client lỗi/tấn công; (h) đưa bộ sinh phân hoạch gốc vào kho mã và viết bản thảo bài báo.
Trên web: chương 5 mục 5.7 và bảng các việc chưa thực hiện; `docs/pc_v3_ket_qua/docs/specs/`.


---

## Ghi nhớ khi trả lời

- Luôn nói rõ số thuộc tập nào (kiểm định 4.613 ảnh hay tập kiểm thử cuối; PlantVillage, PlantDoc hay ảnh hiện trường ngoài), thuộc họ
  3 seed hay họ 5 seed, và ở mức lệch dữ liệu nào (α = 0,1 là mức triển khai; đường cong có đủ α ∈ {100; 10; 1; 0,5; 0,1}).
- **Phân biệt hai bộ số trên web**: mục 4.1–4.6 đo trên tập kiểm định 4.613 ảnh của đề tài; mục 4.7 là quét tham số riêng trên bộ thử 13.101 ảnh
  (trung bình 3 hạt giống). Hai bộ số này không so trực tiếp với nhau. Cũng không dùng "Đợt 2" để gọi bộ quét này — "Đợt 1/2/3" là các mốc
  nghiệm thu của khoa, không phải tên bộ dữ liệu.
- Nói thẳng kết quả âm: 0/8 phép so thuật toán đạt cổng thắng ghi trước, SCAFFOLD-BN 0/4. Đề tài đạt mức **Tối thiểu**, chưa đạt mức Đạt.
- Mô hình triển khai là SCAFFOLD α = 0,1, seed 42, bản lưu vòng 40, chọn theo **nhánh (b)** của luật chọn ghi trước — không phải vì SCAFFOLD đã được
  chứng minh vượt FedAvg (ở α = 0,1, p_holm = 0,787).
- Phân biệt "xác suất của một ảnh" với "độ chính xác của mô hình"; "loss" với "độ trễ"; "khoảng cách tới trần" với "khoảng cách tới trần có cùng bộ tối ưu".
- Khi bị hỏi về điểm yếu, nêu hạn chế kèm bằng chứng đã đo và việc cần làm tiếp, không né tránh. Kết quả âm đã báo đúng như đã đo là điểm mạnh của
  đề tài (luật ghi trước, mã băm khoá đặc tả trước khi chạy).
- Phần huấn luyện trên máy chủ web là kiểm chứng hệ thống (chạy trên ảnh nhiễu ở chế độ smoke); bằng chứng học thật là các checkpoint đã công bố, có mã
  băm, và kiểm chứng tương đương trên Flower (3/3 seed bit-exact ở FedAvg 40 vòng).
- Số byte truyền thông trong báo cáo là đếm trong mô phỏng, không đo trên mạng thật; lợi ích của FL là quyền riêng tư, không phải tiết kiệm băng thông.
