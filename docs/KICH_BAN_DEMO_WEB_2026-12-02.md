# Kịch bản demo trên web + hướng dẫn quay video — 02/12/2026

Bản này thay thế toàn bộ hướng dẫn demo bằng lệnh (`DEMO_FLOWER.bat`, `DO_2_MAY.bat`) trong tài liệu bảo vệ.
Demo trình bày **trên trình duyệt tại `https://datn.tranngochung.id.vn`**, không thao tác dòng lệnh.

Bố cục: (0) mục tiêu đồ án và việc demo chứng minh được gì; (1) ba cách học khác nhau ở chỗ nào; (2) bản đồ thao tác trên web; (3) kịch bản quay video; (4) lời dẫn viết sẵn; (5) bảng "khi bị hỏi thì mở gì"; (6) checklist kỹ thuật quay; (7) phương án dự phòng.

---

## 0. Mục tiêu đồ án — và demo chứng minh được đến đâu

### 0.1. Mục tiêu chính (viết ở chương 1, mục 1.2)

Đề tài trả lời **ba câu hỏi nghiên cứu**:

| # | Câu hỏi | Ý nghĩa |
|---|---|---|
| **Q1** | Khi ảnh chia lệch cho 5 client, **FedAvg đạt gần mô hình Centralized (gom ảnh một nơi) đến mức nào**? | Đo **mức đánh đổi** của việc không gom ảnh |
| **Q2** | **Học chung có hơn mỗi client tự học riêng (Local-only) không**? | Đo **giá trị** của việc học chung |
| **Q3** | Mô hình học chủ yếu từ ảnh trong phòng (PlantVillage) có **giữ được độ chính xác trên ảnh ngoài đồng (PlantDoc)** không? | Đo **giới hạn khi triển khai thật** |

Điểm mấu chốt của đồ án không phải là "làm FL chạy", mà là **cách đo**: luật ghi trước (cổng thắng), báo cáo cả kết quả âm (0/8 phép so thuật toán đạt cổng, SCAFFOLD-BN 0/4), và kiểm chứng tương đương trên Flower.

### 0.2. Câu trả lời ngắn (đã có trên web, mục 5.1)

| Câu hỏi | Trả lời | Con số |
|---|---|---|
| Q1 | Có, nhưng có đánh đổi | PlantVillage: FedAvg 91,16% vs Centralized 96,86% → **−5,7 điểm**. Ở mục 4.7 (quét riêng): α = 100 → gần ngang, α = 0,1 → tách xa rõ |
| Q2 | **Có, rất rõ** | FedAvg 91,16% vs Local-only tốt nhất ~55,7% → **+35 điểm**; Macro-F1 0,8832 vs 0,2707–0,3671 |
| Q3 | **Không, đây là hạn chế lớn nhất** | PlantDoc 269 ảnh: FedAvg ~47,6% so với PlantVillage 91,16% → **−43 điểm**. EXT-FINAL (440 ảnh hiện trường): mọi nhóm chỉ 10–17%, thấp hơn cả mức đoán lớp nhiều ảnh nhất (27,5%) |

### 0.3. Demo chứng minh được gì — bảng đối chiếu thẳng

| Câu hỏi | Demo chứng minh được | Cảnh trong video | **Không** chứng minh được (phải nói bằng lời) |
|---|---|---|---|
| **Q1** | Số trên 4.613 ảnh kiểm định (mục 4.1) + đường cong theo α (mục 4.7) | Cảnh C, D | Video không cho thấy toàn bộ đường cong 5 mức × 3 hạt giống (là kết quả offline trên GPU) |
| **Q2** | **Mạnh nhất.** Một ảnh cụ thể: Local-only đoán sai, FedAvg/Centralized đoán đúng, và web tự chỉ ra client nào **0 ảnh** của nhóm đó + bảng 38 nhóm × 5 client ở mục 2.3 | Cảnh A, B | Không chứng minh được chặn "cổng thắng" 0/8 bằng bảng số (web chỉ có luật và kết quả 0/8 bằng chữ ở chương 3 mục 3.3, không có bảng từng phép so) |
| **Q3** | Yếu nhất. Chỉ có: chuyển nguồn ảnh ở mục 4.1 (PlantVillage ↔ PlantDoc) + thẻ thứ 3 ở mục 5.1 | Cảnh E | **Không** chứng minh được EXT-FINAL 10–17% và "đánh đổi làm lỗi" — phải nói bằng lời |
| Hệ thống | Flower chạy thật, mã băm khớp từng bit, phát hiện client gửi sai | Cảnh G, H | — |

**Kết luận quan trọng:** video **không** thay thế được phần kết quả. Video chứng minh **"hệ thống chạy đúng và ba cách học khác nhau thật sự khác nhau"**; các con số trong báo cáo vẫn phải trình bày bằng slide/bảng. Trong lúc demo, luôn nói câu:

> "Video này cho thấy ba cách học khác nhau thật sự khác nhau trên cùng một ảnh và hệ thống chạy đúng. Còn các con số em trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định."

---

## 1. Ba cách học khác nhau ở chỗ nào

Cả ba dùng **cùng một kiến trúc mạng** (MobileNetV3-Small, 38 lớp đầu ra, khởi tạo từ ImageNet) và **cùng một tập ảnh huấn luyện 37.238 ảnh**. Khác biệt chỉ nằm ở: ảnh có rời khỏi nơi nó được ghi hay không, và ai là người gộp trọng số.

| | **Centralized (Tập trung)** | **Phân tán (FedAvg / SCAFFOLD)** | **Local-only (Cục bộ đơn lẻ)** |
|---|---|---|---|
| Ảnh nằm ở đâu khi học | Gom **tất cả** 37.238 ảnh về một máy chủ | Ảnh **không rời** cơ sở: client 0 = 5.434 ảnh, client 1 = 7.858, client 2 = 5.376, client 3 = 8.495, client 4 = 10.075 | Ảnh không rời cơ sở, giống phân tán |
| Ai gộp trọng số | Không cần gộp — một người học hết | Máy chủ gộp: \(w = \sum_k \frac{n_k}{n} w_k\) (trọng số theo số ảnh mỗi client) | **Không ai gộp** — 5 mô hình độc lập |
| Thứ được học | Ranh giới đủ **38/38 nhóm** | Ranh giới đủ 38 nhóm, **dù không client nào có đủ 38 nhóm** (mỗi client chỉ có 20–27 nhóm) | Chỉ nhóm của mình: **23/24/20/27/24 nhóm** (client 0/1/2/3/4) |
| Thứ **không** học được | Không có ràng buộc nào | Không học được phần đặc trưng riêng của từng cơ sở | **Mọi nhóm chưa từng thấy** → không thể nhận ra, thường đoán sai với độ tin cậy cao |
| Số trên web (tập kiểm định 4.613 ảnh) | Top-1 **96,86%**, Macro-F1 **0,9629** (AdamW); bản SGD 0,9549 | FedAvg Top-1 **91,16%**, Macro-F1 **0,8832**; SCAFFOLD Macro-F1 **0,9013** | Macro-F1 **0,2707 → 0,3671** (5 client) |
| Cái được bảo vệ | Không bảo vệ được gì (vi phạm sở hữu dữ liệu, tốn băng thông gom ảnh) | Giữ được ảnh ở cơ sở; đánh đổi ~3,1 lần dung lượng so với gom ảnh thô | Giữ được ảnh, nhưng mô hình yếu vì mỗi nơi chỉ biết một phần bệnh |

Cách nói ngắn gọn trước hội đồng:

- **Tập trung**: "gom hết ảnh về một chỗ để học → học được đủ 38 nhóm, đó là mức trần tham chiếu, nhưng làm mất đúng cái điều kiện bài toán này đặt ra."
- **Phân tán**: "ảnh không rời cơ sở; mỗi nơi học một vòng trên ảnh của mình rồi gửi **bản cập nhật trọng số**, máy chủ gộp theo số ảnh. Nhờ vậy mô hình chung nhìn được cả 38 nhóm dù không client nào từng thấy đủ 38 nhóm."
- **Local-only**: "năm nơi tự học, không ai nói với ai. Mỗi nơi chỉ biết 20–27/38 nhóm, nên gặp nhóm lạ là đoán sai — đây chính là điều học phân tán giải quyết."

---

## 2. Bản đồ thao tác trên web

Thanh đầu trang có 8 mục. Ba mục cuối là phần demo; mục **Phụ lục kỹ thuật** vào từ chân trang.

| Mục | Đường dẫn | Dùng để demo cái gì |
|---|---|---|
| 2. Dữ liệu | `#du-lieu` | Mục 2.3: bảng **38 nhóm × 5 client** — số ảnh mỗi ô + tỉ lệ nhận đúng của mô hình học riêng. **Đây là bằng chứng cứng cho Q2** |
| 3. Phương pháp | `#phuong-phap` | Ba trụ cột Centralized / FedAvg / Local-only + 4 bước FedAvg + công thức gộp |
| 4. Kết quả | `#ket-qua` | Mục 4.1 (tổng hợp 14 mô hình + đổi nguồn ảnh), 4.5 (ba cách nhận diện), 4.7 (quét mức lệch α) |
| 5. Kết luận | `#ket-luan` | Mục 5.1: **3 thẻ trả lời đúng 3 câu hỏi nghiên cứu** |
| Demo · Chẩn đoán ảnh | `#chan-doan` | **Cảnh quan trọng nhất**: một ảnh, ba cách trả lời cùng lúc |
| Demo · Cộng đồng tham gia | `#hoc-lien-ket` | Cơ chế FL chạy thật trên trình duyệt: ảnh ở lại máy, chỉ gửi trọng số lớp cuối |
| Demo · Đo qua mạng | `#flower` | Điều phối Flower, mã băm SHA-256 khớp từng bit, phát hiện client gửi sai |
| Phụ lục kỹ thuật | `#phu-luc` (mục D) | Bấm "Bắt đầu" để chạy thử FedAvg 2 vòng / 5 client ngay trên máy chủ |

Trang Chẩn đoán ảnh có sẵn **19 ảnh mẫu có nhãn** (12 PlantVillage + 7 PlantDoc), lọc được theo độ khó: "Nhận đúng cao / trung bình / thấp".

---

## 3. Kịch bản quay video — 5 phút, 8 cảnh

Chuẩn bị trước: 4 tab đã đăng nhập `#chan-doan`, `#ket-qua`, `#du-lieu`, `#flower`. Tắt thông báo trình duyệt.

### Cảnh A — "Ba cách học, một ảnh" (0:00 → 1:00) — trang `#chan-doan`

1. Bấm menu **Demo · Chẩn đoán ảnh**.
2. Ở ô "Chọn ảnh lá": bấm chip lọc **"Nhận đúng thấp"** → lưới ảnh mẫu chỉ còn ảnh khó (PlantDoc ngoài đồng). Bấm ảnh **`13-Potato_Early_blight-PD.jpg`** (Potato – Early blight, ảnh ngoài đồng).
   - Vì sao chọn ảnh này: đây là ảnh mà **Local-only sai** nhưng **FedAvg/Centralized đúng** → hiện ra đúng đường kết luận của đồ án.
3. Ở thanh "Nhãn thật", chọn đúng `Potato — Early blight`. (Không chọn thì web hiện "chưa biết nhãn thật" và không chấm ✓/✕.)
4. Bấm nút lớn **"Chẩn đoán bằng cả 3 cách"**. Đợi ~10–20 giây.
5. Thẻ **Local only** đang mở: đọc nhanh dòng tiêu đề **"x/5 client nhận đúng nhóm thật"**, rồi tới khối *"Vì sao các client khác nhau"* — web tự nêu client nào có **0 ảnh** của nhóm này.
   - Lời dẫn: "Năm client tự học, không chia sẻ trọng số. Với ảnh này, chỉ 2/5 client đoán đúng; client còn lại không có ảnh của nhóm Early blight trong dữ liệu của mình nên không thể nhận ra."
6. Bấm **"Tổng hợp các mô hình"** → hộp thoại mở ra, hiện bảng Centralized / FedAvg / SCAFFOLD / 5 Local-only trên **cùng một ảnh**.
   - Lời dẫn: "Cùng một ảnh, mô hình học phân tán và mô hình tập trung đều đoán đúng; cục bộ đơn lẻ thì không."

### Cảnh B — "Vì sao Local-only sai" (1:00 → 1:30) — trang `#du-lieu`

1. Menu **2. Dữ liệu** → cuộn tới mục **2.3 "Dữ liệu của từng client"**.
2. Mở mục gập **"Xem bảng đầy đủ 38 nhóm × 5 client"** → bảng nhiệt 38 hàng × 5 cột.
3. Bấm nút chuyển **"Số ảnh để học" → "Tỉ lệ nhận đúng"** → các ô trống (client không có ảnh của nhóm đó) hiện **0%**.
4. Chỉ vào ô trống tương ứng nhóm Potato – Early blight.
   - Lời dẫn: "Đây là bản chứng cứng: ở các ô không có ảnh, tỉ lệ nhận đúng của mô hình học riêng luôn bằng 0%. Không phải mô hình học kém — là không có dữ liệu để học."
5. Quay lên đầu trang để thấy thẻ **"18/38 nhóm có từ 90% ảnh trở lên nằm ở một client"** (mục 2.2).

### Cảnh C — "Số liệu chính thức" (1:30 → 2:10) — trang `#ket-qua`

1. Menu **4. Kết quả** → tab con **Tổng hợp** (mục 4.1).
2. Chỉ vào bảng: dòng **Centralized**, **FedAvg**, **SCAFFOLD**, **5 dòng Local-only**; cột "PlantVillage: đúng" và "Macro-F1".
   - Lời dẫn: "Trên 4.613 ảnh kiểm định: tập trung 96,86%, FedAvg 91,16%, SCAFFOLD macro-F1 0,9013, cục bộ đơn lẻ chỉ 0,27–0,37. Học phân tán đánh đổi 5,7 điểm so với gom hết ảnh, và thu được 35 điểm so với tự học riêng."

### Cảnh D — "Mức đánh đổi theo độ lệch dữ liệu" (2:10 → 2:40) — trang `#ket-qua`

1. Tab con **"Phân tán và tập trung"** (mục 4.7): biểu đồ quét theo mức lệch Dirichlet α.
   - Lời dẫn: "Ở α = 100 (IID) phân tán gần tập trung; càng lệch dữ liệu (α = 0,1) hai đường càng tách xa. Đây là câu trả lời câu hỏi 1: học phân tán tiệm cận tập trung khi dữ liệu đồng đủ, và chịu đánh đổi khi dữ liệu lệch."
2. **Nói ngay phạm vi**: "Đây là lần quét riêng trên 13.101 ảnh, khác tập với 4.613 ảnh kiểm định, nên không so trực tiếp với bảng ở mục 4.1."

### Cảnh E — "Giới hạn khi ra ngoài đồng" (2:40 → 3:05) — trang `#ket-qua` + `#ket-luan`

1. Quay lại tab con **"Tổng hợp"** (mục 4.1) → bấm nút chuyển nguồn ảnh **"PlantVillage" → "PlantDoc"**: cột số đổi sang cột "ảnh ngoài đồng", mọi mô hình tụt mạnh.
   - Lời dẫn: "Cùng tập kiểm định, nhưng đổi sang ảnh ngoài đồng thì điểm sụt rõ: mô hình học chủ yếu từ ảnh trong phòng nên độ chính xác ngoài đồng thấp hơn nhiều."
2. Menu **5. Kết luận** → mục **5.1**: ba thẻ trả lời 3 câu hỏi nghiên cứu. Chỉ vào **thẻ thứ 3** ("Từ ảnh trong phòng sang ngoài đồng").
   - Lời dẫn: "Đây là câu trả lời câu hỏi 3: độ chính xác không giữ được khi ra ngoài đồng, và đây là hạn chế lớn nhất của đồ án."

### Cảnh F — "Cơ chế: ảnh không rời máy" (3:05 → 3:30) — trang `#hoc-lien-ket`

1. Menu **Demo · Cộng đồng tham gia**.
2. Chỉ vào 3 thẻ ý đầu trang: "Ảnh ở lại máy bạn" / "Chỉ gửi trọng số lớp cuối (38.950 tham số, ~156 KB)" / "Máy chủ gộp khi đủ người".
3. Chỉ nhanh 4 bước trong khung "Tham gia bằng mã" (nhập mã → gán nhóm cho ảnh → huấn luyện tại máy này → gửi trọng số).
   - Lời dẫn: "Đây là phiên học phân tán thật, chạy trong trình duyệt: ảnh không bao giờ tải lên máy chủ, trình duyệt tự học lớp cuối rồi gửi 156 KB trọng số. Phần này đòi hỏi mã tham gia do người tổ chức phát nên em chỉ trình bày cơ chế."

### Cảnh G — "Flower chạy thật và mã băm khớp" (3:30 → 4:20) — trang `#flower`

1. Menu **Demo · Đo qua mạng**.
2. Mở mục gập **"Phiên thử có sẵn trên máy chủ web"** → bấm nút **"Chạy kiểm chứng ngay (khoảng 30 giây)"**.
   - Nếu máy chủ yêu cầu quyền quản trị: đăng nhập tại `/quan-tri` rồi quay lại (nếu không muốn đăng nhập, **bỏ qua bước này** và dùng bằng chứng đã lưu bên dưới).
3. Sau khi phiên chạy xong, chỉ vào:
   - Bảng "Chuỗi mã băm khớp đến checkpoint": mã băm đầu vào của vòng r+1 = mã băm sau gộp của vòng r.
   - Ô "**Trọng số gửi đúng từng bit**": số lượt so sánh đạt/không đạt.
   - Ô "**Thử cố tình sai** → "Bị loại": mô phỏng client gửi trọng số sai, máy chủ phát hiện qua mã băm và loại bỏ.
   - Lời dẫn: "Máy chủ tự tính lại mã băm và so với mã băm client khai; các lượt so đều khớp, tức trọng số đến máy chủ không sai một bit. Khi client cố tình gửi sai, máy chủ phát hiện và loại cập nhật đó."

### Cảnh H — "Bấm nút huấn luyện thật" (4:20 → 4:50) — Phụ lục D

1. Vào `#phu-luc`, tới mục **D. Kiểm thử hệ thống học phân tán trên máy chủ**.
2. Nhấn **"FedAvg qua Flower · 5 client"** (mặc định), bấm **"Bắt đầu"** → sơ đồ máy chủ + 5 client sáng lên, thanh tiến trình chạy, bảng "Theo dõi tiến trình" hiện số tiến trình Python và mã băm mô hình chung.
3. Bấm **"Dừng tiến trình"** sau khoảng 30 giây.
   - Lời dẫn: "Đây là 6 tiến trình Python thật (1 máy chủ + 5 client) trao đổi trọng số qua gRPC ngay trên máy chủ. Mô hình học trên ảnh nhiễu nên độ chính xác ở mức đoán ngẫu nhiên 1/38 là đúng kỳ vọng — phần được chứng minh là tính toán và điều phối, không phải độ chính xác."

**Chốt video (nói thẳng, không nói trước):**
> "Các con số em vừa trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định. Phần demo này chỉ chứng minh hệ thống chạy đúng: điều phối, phép gộp, và việc trọng số truyền qua mạng không sai một bit."

---

## 4. Lời dẫn viết sẵn (chép vào giấy, đọc khi quay)

**Mở đầu (10 giây):**
> "Em xin trình bày demo trên web của nhóm. Web này chạy đúng mô hình đang được báo cáo. Em sẽ dùng một ảnh lá để so sánh ba cách học: tập trung, học phân tán, và cục bộ đơn lẻ."

**Cảnh A:**
> "Đây là một ảnh ngoài đồng, nhóm Potato – Early blight. Ở thẻ Local only, em chọn luôn nhãn thật để web chấm giúp. Kết quả: chỉ một phần client đoán đúng. Lý do web tự nêu ngay dưới đây — những client còn lại **không có ảnh nào** của nhóm bệnh này trong dữ liệu của họ, nên về nguyên tắc họ không thể nhận ra. Bấm 'Tổng hợp các mô hình' để thấy cùng ảnh này đi qua Centralized, FedAvg, SCAFFOLD và cả 5 mô hình cục bộ."

**Cảnh B:**
> "Đây là bằng chứng có hệ thống: bảng 38 nhóm × 5 client. Ở những ô không có ảnh, tỉ lệ nhận đúng của mô hình học riêng luôn bằng 0%. Không phải mô hình học kém — là không có dữ liệu để học. Và 18 trong 38 nhóm có từ 90% ảnh trở lên nằm ở một client."

**Cảnh C:**
> "Ở chương 4, trên 4.613 ảnh kiểm định: tập trung đạt 96,86% và macro-F1 0,9629; FedAvg 91,16% và 0,8832; SCAFFOLD 0,9013; cục bộ đơn lẻ chỉ 0,27–0,37. Tức là học phân tán đánh đổi khoảng 5,7 điểm so với gom hết ảnh, và thu được 35 điểm so với tự học riêng."

**Cảnh D:**
> "Ở mục 4.7 em quét 5 mức lệch dữ liệu. Ở α = 100, tức chia đều, phân tán gần bằng tập trung; càng lệch, hai đường càng tách xa. Lưu ý đây là lần quét riêng trên 13.101 ảnh, không so trực tiếp với bảng 4.1."

**Cảnh E:**
> "Đây là câu hỏi thứ ba của đồ án: mô hình học chủ yếu từ ảnh trong phòng thì giữ được độ chính xác ngoài đồng không? Câu trả lời là không — cột PlantDoc tụt mạnh, và ở chương 5 em nói rõ đây là hạn chế lớn nhất, kể cả bộ kiểm thử hiện trường ngoài đồng thì mọi nhóm chỉ đạt 10–17%."

**Cảnh F:**
> "Ở trang cộng đồng, ảnh không bao giờ rời máy người dùng; trình duyệt tự học lớp cuối và chỉ gửi 38.950 tham số, tức khoảng 156 KB."

**Cảnh G:**
> "Ở trang đo qua mạng, em chạy một phiên Flower ngay bây giờ. Máy chủ tự tính lại mã băm trọng số và so với mã băm client khai; các lượt so đều khớp. Khi em mô phỏng một client gửi sai trọng số, máy chủ phát hiện qua mã băm và loại cập nhật đó."

**Cảnh H + chốt:**
> "Và đây là bấm nút huấn luyện thật trên máy chủ: 6 tiến trình Python trao đổi trọng số qua gRPC. Em xin nói rõ trước: các phần demo chỉ chứng minh hệ thống chạy đúng — điều phối, phép gộp, và trọng số truyền qua mạng không sai một bit — chứ không phải độ chính xác. Số em báo cáo ở chương 4 là đo offline trên 4.613 ảnh kiểm định."

---

## 5. Bảng "khi bị hỏi thì mở gì" — tra cứu nhanh trong lúc trình bày

| Câu hỏi của hội đồng | Mở tab / vị trí | Chỉ vào đúng ô này |
|---|---|---|
| "Mục tiêu đồ án là gì?" | `#gioi-thieu` | Mục **1.2 Câu hỏi nghiên cứu** (3 câu) |
| "Ba cách học khác nhau chỗ nào?" | `#phuong-phap` | 3 thẻ trụ cột (Centralized / FedAvg / Local-only) + **công thức gộp** \(w = \sum \frac{n_k}{n} w_k\) |
| "Số 96,86% / 91,16% / 0,27–0,37 ở đâu?" | `#ket-qua` → tab "Tổng hợp" | Bảng mục 4.1, dòng Centralized / FedAvg / SCAFFOLD / 5 dòng Local |
| "Chênh bao nhiêu so với tập trung?" | `#ket-luan` → 5.1 | **Thẻ 1** "So với gom ảnh (Centralized)" |
| "Học chung hơn tự học riêng không?" | `#ket-luan` → 5.1 | **Thẻ 2** "So với học riêng (Local-only)" |
| "Ngoài đồng thì sao?" | `#ket-luan` → 5.1 | **Thẻ 3** "Từ ảnh trong phòng sang ngoài đồng" |
| "Vì sao Local-only kém? Ai biết chứng cứ?" | `#du-lieu` → mục 2.3 | Bảng 38 nhóm × 5 client, nút **"Tỉ lệ nhận đúng"** → ô 0% |
| "Mỗi client học bao nhiêu nhóm?" | `#du-lieu` → mục 2.3 | Thẻ từng client (23/24/20/27/24 nhóm) |
| "Càng lệch dữ liệu thì sao?" | `#ket-qua` → tab "Phân tán và tập trung" | Biểu đồ quét 5 mức α |
| "0/8 phép so là gì? Cổng thắng?" | `#phuong-phap` → 3.3 (luật); `#ket-luan` → 5.3 (nhắc lại) | Mục 3.3 "Luật cổng thắng"; mục "Thuật toán chịu non-IID" |
| "Số có bị nhập tay không?" | `#phu-luc` → A | "**Đối chiếu kết quả suy luận**" (khớp tuyệt đối) + "**Kiểm tra trùng ảnh**" |
| "Dữ liệu có bị rò không?" | `#phu-luc` → B | Mã băm SHA-256 của mô hình, dữ liệu, phân hoạch |
| "Ảnh có rời máy không?" | `#hoc-lien-ket` | 3 thẻ ý đầu trang |
| "Flower có chạy thật không?" | `#flower` | Mục "Chuỗi mã băm khớp đến checkpoint" + ô "Trọng số gửi đúng từng bit" |
| "Bảo mật riêng tư thế nào?" | `#ket-luan` → 5.2 | Mục hạn chế "Bảo vệ riêng tư mạnh hơn" |
| "Còn làm được gì nữa?" | `#phu-luc` → C | "Hạng mục kỹ thuật" |

---

## 6. Checklist kỹ thuật quay

- [ ] Độ phân giải 1920×1080, tỉ lệ 100%, trình duyệt **không** ở chế độ toàn màn hình (để giữ thanh điều hướng trong khung hình).
- [ ] Zoom trình duyệt 100%, ẩn thanh đánh dấu (Ctrl+Shift+B), ẩn cảnh báo quyền (cần quyền cho thông báo mới).
- [ ] Tắt thông báo trình duyệt, tắt trình diễn slide, tắt phần mềm quét virus tạm thời nếu làm chậm.
- [ ] Mạng: dùng dây/mifi ổn định; **không** dùng VPN/WARP; mở sẵn 4 tab `#chan-doan`, `#ket-qua`, `#du-lieu`, `#flower`.
- [ ] Kiểm tra trước khi quay: `/api/evidence/summary` còn `available: true`, trang `#ket-qua` tab "Tổng hợp" vẽ được biểu đồ (không trắng), bảng 38 nhóm × 5 client ở `#du-lieu` mở được.
- [ ] Chọn sẵn ảnh mẫu `13-Potato_Early_blight-PD.jpg`; đừng upload ảnh từ máy trong lúc quay (mất thời gian và rủi ro sai file).
- [ ] Chừa 20 giây đệm ở đầu và cuối; không sửa lỗi giữa lúc quay (nếu hỏng → dừng, nói "em dùng bản đã lưu", mở bảng số liệu ở `#ket-qua`).
- [ ] Quay **một lần liền** 5 phút; nếu vấp thì dừng 3 giây rồi quay lại từ đầu cảnh đó.

---

## 7. Phương án dự phòng khi web lỗi

1. **Web chậm/sập trong lúc quay** → chuyển sang bảng số liệu tĩnh: `#ket-qua` tab "Tổng hợp" vẫn là số chính thức; nói "bảng này là số em báo cáo ở chương 4".
2. **Không đăng nhập quản trị được** → bỏ Cảnh G và Cảnh H, dùng bằng chứng đã lưu ở mục "Chuỗi mã băm khớp đến checkpoint" (mục gập sẵn trong trang Flower) và bảng "Phân tán và tập trung" ở `#ket-qua`.
3. **Cần dự phòng cứng** → quay sẵn 1 video 6–8 phút lúc nhiều giờ trội nhất, có đủ Cảnh A + B + C + G, rồi dùng làm bản dự phòng trong khi trình bày trực tiếp.

---

## 8. Ba câu hội đồng hay hỏi đúng lúc demo

| Câu hỏi | Trả lời |
|---|---|
| "Số trên demo này có dùng trong báo cáo không?" | "Không. Demo chạy CPU, ảnh ít, vòng ít, mô hình khởi từ ImageNet nên chỉ chứng minh hệ thống. Số báo cáo là các run 40 vòng trên GPU, đo trên 4.613 ảnh kiểm định." |
| "Tại sao 5 client mà trong báo cáo nói là 5 cơ sở?" | "5 client là 5 phân vùng của cùng một bộ ảnh — mô phỏng non-IID, không phải 5 nông hộ thật. Nhóm đã kiểm chứng tương đương trên Flower: FedAvg 40 vòng khớp từng bit ở 3/3 hạt giống." |
| "Demo có làm giảm số liệu không?" | "Không. Web đọc số từ registry đã kiểm SHA-256 của checkpoint và manifest; sai một byte là ẩn số (fail-closed). Nhóm đã chấm lại 4.613 ảnh trên CPU: 14/14 phép so khớp tuyệt đối với số công bố." |
