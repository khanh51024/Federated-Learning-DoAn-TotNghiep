# GIẢI THÍCH ĐỒ ÁN CHO "NGƯỜI THƯỜNG" (bản đầy đủ, không kỹ thuật)

> Tài liệu này viết để bạn đọc và hiểu được toàn bộ đồ án mà **không cần biết gì về AI/học máy**.
> Đọc file này trước khi đi bảo vệ. Mọi thứ trên web cũng được giải thích ở đây.

---

## PHẦN 0 — ĐỌC PHẦN NÀY TRƯỚC NHẤT: ĐỒ ÁN NÀY LÀM CÁI GÌ?

### 0.1. Câu chuyện vấn đề (nói thẳng, không vòng vo)

Nghe một câu chuyện có thật:

> Ở Việt Nam có hàng trăm trang trại trồng cam, khoai tây, cà chua, hành… và nhiều viện nghiên cứu.
> Mỗi nơi có một cái máy tính và một chiếc điện thoại chụp được ảnh lá cây bị bệnh.
> Ai cũng muốn biết "lá này bị bệnh gì?" — để kịp thuốc, tránh mất cả vụ.
>
> Nhưng không ai muốn gửi ảnh của mình cho người khác. Vì:
> - Ảnh là **tài sản riêng** của trang trại (nó là dữ liệu kinh doanh, có giá trị thương mại).
> - Gửi hàng chức nghìn ảnh qua Internet tốn băng thông, chậm, mất mạng là mất trắng dữ liệu.
> - Có thể ai đó lấy ảnh của mình để làm việc khác mà không hỏi.

Vậy làm sao? **Có 2 cách vốn vẩn:**

- **Cách 1 (dễ nhất):** Gom hết ảnh về một máy chủ, dạy một mô hình duy nhất. → Giải quyết được bài toán, nhưng **vi phạm đúng cái rào cản** ở trên. Người ta sẽ không đồng ý.
- **Cách 2 (cái đồ án này giải quyết):** **Ảnh cứ nằm tại chỗ.** Chỉ có "bài học" (số học của mô hình) di chuyển.

**Đó chính là "Học Liên Kết" (Federated Learning).** Tên gọi chính thức nghe khó, nhưng ý nghĩa thì:
> **Dữ liệu đi, tri thức về dữ liệu đi.** Ngược với cách truyền thống.

### 0.2. Nếu phải nói đồ án này trong 1 câu (dùng câu này khi mở lời)

> "Đồ án xây dựng và đánh giá một hệ thống **học liên kết** để nhận diện bệnh trên cây trồng từ 38 nhóm lá khác nhau, trong đó **dữ liệu ảnh không bao giờ rời khỏi nơi nó được tạo ra**, và hệ thống này đã được kiểm chứng bằng **mã băm SHA-256**, **chạy thật với Flower**, và **báo cáo đầy đủ cả kết quả xấu**."

### 0.3. Ba câu hỏi nghiên cứu (hội đồng chắc chắn hỏi 3 câu này)

Đồ án của bạn trả lời 3 câu hỏi. Nhớ là **3 câu, không phải 4, không phải 2**:

| # | Câu hỏi | Trả lời ngắn | Ở đâu trên web |
|---|---|---|---|
| **Q1** | Học liên kết (FedAvg) có đạt gần bằng cách gom hết về một chỗ (tập trung) không? | **Có, khi dữ liệu các nơi tương đối đồng đều.** Chênh lệch chỉ ~2–2,8 điểm %. Nhưng khi dữ liệu quá lệch (mỗi nơi một bệnh riêng) thì FedAvg rơi ~8 điểm %. | Chương 1 (mục 1.3), Chương 5 (mục 5.1) |
| **Q2** | Học chung (liên kết) có tốt hơn học riêng (mỗi nơi tự học) không? | **Có, và càng lệch dữ liệu thì càng thắng rõ.** Chênh lệch tăng từ ~+3,7 điểm % (dữ liệu đồng đều) lên tới **+54,5 điểm %** (dữ liệu rất lệch). | Chương 5 (mục 5.1), Demo Chẩn đoán |
| **Q3** | **Tại sao** dữ liệu lệch lại làm học liên kết suy giảm? | Vì mỗi nơi học theo dữ liệu riêng quá khác nhau → các "cập nhật" của các nơi **chỉ theo hướng riêng**, trung bình cộng bị loãng (độ tương đồng giữa hướng học rơi từ 0,909 xuống 0,615). Thêm lệch thống kê BatchNorm và thiếu lớp bệnh tại client. | Chương 5 (mục 5.2, 5.3) |

### 0.4. "Kết quả xấu" trong đồ án là ĐỨNG ĐẮN, không phải thất bại

Trong đồ án có một câu rất quan trọng mà bạn **phải nói ra trước khi hội đồng hỏi**:

> Mô hình học trên ảnh phòng thí nghiệm (PlantVillage) thì đạt ~96,86%. Nhưng đưa ra **ngoài đồng thật** (PlantDoc / ảnh hiện trường) thì rơi xuống còn ~54% (tập trung) / ~48% (FedAvg) / ~21–28% (học riêng).

Đây **không phải lỗi của đồ án**. Đây là **kết quả trung thực** mà phần lớn đồ án sinh viên giấu đi. Đồ án của bạn:
1. **Nói thẳng** giới hạn này.
2. **Đo đoán** nó (mục 5.3, tab "Phân tích lỗi").
3. **Chỉ ra nguyên nhân** (mô hình học "sạch" nên không quen với ảnh nhiều nhiễu).

Khi hội đồng hỏi "sao điểm thấp thế?" → đây là câu trả lời của bạn, và nó là điểm cộng lớn.

---

## PHẦN 1 — GIẢI THÍCH TỪNG KHÁI NIỆM (bằng ẩn dụ, không công thức)

### 1.1. "Mô hình" (model) là gì?

> Mô hình = **một cái máy tính nhỏ đã được dạy nhận diện lá cây.**
> Nó giống cái "bộ não nhân tạo" gồm hàng triệu **con số** (gọi là trọng số).
> Những con số này ban đầu là **ngẫu nhiên** (máy chưa biết gì cả).

Ví dụ để hội đồng hỏi:
> "Có thể hỏi: bao nhiêu con số? → **MobileNetV3-Small, khoảng 1,56 triệu tham số**, mô hình rất nhẹ, chạy được trên điện thoại."

### 1.2. "Dữ liệu" (data) và "nhãn" (label)

> Mỗi ảnh lá cây là **một dòng dữ liệu**: ảnh + **nhãn** (câu trả lời đúng, ví dụ "Cam — vàng da cam").
> Tập hàng nghìn ảnh kèm nhãn = "bộ dữ liệu". Nhà khoa học dày công gán nhãn cho bạn.

Trong đồ án: **38 nhóm** (cây × tình trạng). Ví dụ: "Cam — vàng da cam", "Khoai tây — mục sương", "Cà chua — đốm vi khuẩn", "Dâu tây — lá khỏe".

### 1.3. "Huấn luyện" (training) = học

Mô hình học như thế nào? Rất đơn giản:

1. Cho mô hình xem **1 ảnh**.
2. Mô hình **đoán**.
3. **So sánh** với nhãn đúng → sai thì "điểm" trừ.
4. **Tinh chỉnh lại các con số** bên trong theo hướng đoán đúng hơn.
5. Lặp lại hàng chục nghìn lần.

> **Dịch ra đời thường:** giống học sinh làm bài tập — làm sai thì biết sai ở đâu, sửa lại, làm tiếp.

### 1.4. "Vòng" (round) và "epoch" — dùng khi demo Flower

| Từ | Nghĩa đời thường |
|---|---|
| **epoch** (vòng lượt) | Quét **qua hết một lần** tập ảnh của nơi đó. Giống "học hết một chương sách". |
| **round** (vòng) | Một lần **gửi mô hình xuống → 5 nơi học → gửi kết quả lên → gộp**. Giống "một đợt học chung của cả lớp". |

Trong đồ án: **40 vòng**, mỗi vòng mỗi nơi học **1 epoch**. Flower chỉ để **kiểm chứng cơ chế chạy thật**, không dùng để đo điểm.

### 1.5. "Trọng số" (weights) — thứ đi duyển, không phải thứ đi với

> Trọng số = **mấy con số bên trong mô hình**. Kích thước mô hình MobileNetV3-Small ≈ vài MB.

Điểm mấu chốt của Federated Learning:
> **Ảnh = nặng (vài trăm KB–MB mỗi ảnh, hàng chức nghìn ảnh). Trọng số = nhẹ (vài MB cho CẢ mô hình).**

Nên gửi "trọng số" qua mạng rẻ hơn gửi "ảnh" cực kỳ nhiều lần. Đó là lý do kỹ thuật của toàn bộ đồ án.

### 1.6. "Dữ liệu không đồng đều" (Non-IID) — khái niệm quan trọng nhất

**IID** = "Independent and Identically Distributed" = dữ liệu giống nhau ở mọi nơi.

> Ví dụ giả định: cả 5 nơi đều có đủ 38 bệnh, với số lượng ảnh giống nhau. → Dữ liệu **IID** (lý tưởng).
> Nhưng đời thực thì không bao giờ thế.

**Non-IID** = mỗi nơi có dữ liệu **khác nhau**.

> Ví dụ thật:
> - Trang trại Đà Lạt trồng khoai tây & cà chua → chỉ có bệnh của khoai tây/cà chua.
> - Trang trại Tiền Giang trồng cam, quýt → chỉ có bệnh cam.
> - Trang trại Đắk Lắk trồng cà phê → lại một nhóm khác.

Hệ quả trong đồ án (đây là **ý chính** của toàn bộ đồ án):
> - Mỗi nơi chỉ biết **20–27 trong 38** bệnh.
> - Có những bệnh **gần như 90–100% ảnh nằm ở đúng một nơi** (18/38 nhóm như vậy).
> - Nơi **không có ảnh** của bệnh X → mô hình học riêng của nơi đó **chắc chắn không nhận ra** bệnh X (điểm = 0%).

### 1.7. "Dirichlet α" — cách mô phỏng dữ liệu lệch (giải thích siêu đơn giản)

Người ta cần **tạo ra** dữ liệu lệch để thử nghiệm. Đồ án dùng tham số **α (alpha)**:

> **α = 100** (hoặc 10): dữ liệu **gần như đồng đều** — mỗi nơi có đủ 38/38 nhóm, ảnh chia đều.
> **α = 0,1**: dữ liệu **rất lệch** — mỗi nơi chỉ có 20–27/38 nhóm, ảnh dồn lệch hẳn.

Bảng 3.3 trong báo cáo liệt kê đủ 5 mức α: từ 38/38/38/38/38 nhóm (α = 100, α = 10) xuống 23/24/20/27/24 nhóm (α = 0,1).

**Câu chuyện để giải thích cho thầy cô:**
> "α là 'độ méo' của dữ liệu. α càng nhỏ thì dữ liệu càng bị dồn cục, giống thực tế nông nghiệp Việt Nam — mỗi vùng trồng cây gì là chỉ gặp bệnh của cây đó. Đồ án thử nghiệm 5 mức α để biết FedAvg chịu được tới đâu."

### 1.8. "Top-1" và "Macro-F1" — hai cách chấm điểm

Hội đồng hay hỏi: "Sao có hai loại điểm?"

**Top-1** (đơn giản nhất):
> Cho 100 lá cây vào. Mô hình đoán ra "bệnh A" cho lá thứ nhất — đúng là bệnh A thì được điểm.
> **Điểm Top-1 = số lá đoán đúng trong 100 lá.**
> Ưu điểm: dễ hiểu, giống điểm thi.
> Nhược điểm: **bệnh nào nhiều ảnh thì chiếm điểm nhiều**. Ví dụ "Cam — vàng da cam" có 3.595 ảnh, "Khoai tây — khỏe" chỉ 108 ảnh (chênh 33 lần). Nên mô hình chỉ cần giỏi ở bệnh nhiều ảnh là đã có Top-1 cao.

**Macro-F1** (công bằng hơn):
> Chấm điểm **riêng cho từng bệnh**, rồi lấy **trung bình cộng** của tất cả bệnh.
> Bệnh có 10 ảnh hay 3.000 ảnh → **coi trọng ngang nhau**.

**Cách giải thích ngắn cho hội đồng:**
> "Top-1 giống chấm điểm thi tổng — bài dễ (nhiều ảnh) kéo điểm lên, bài khó bị chìm. Macro-F1 giống chấm điểm trung bình từng môn — môn nào cũng phải giỏi. Vì dữ liệu lệch mạnh giữa các bệnh, đồ án luôn báo **cả hai**, và tách riêng kết quả theo nguồn ảnh (phòng thí nghiệm / ngoài đồng) để không trộn."

### 1.9. "PlantVillage" và "PlantDoc" — hai nguồn ảnh (đây là điểm hay bị hỏi)

| | **PlantVillage** | **PlantDoc** |
|---|---|---|
| Ảnh chụp ở đâu | Phòng thí nghiệm, nền xám/đen sạch | Ngoài đồng, nhiều nhiễu |
| Trong ảnh có gì | Một chiếc lá đã cắt, ngắn | Cả cành cây, nắng, sâu bọ, bóng râm |
| Số ảnh trong bộ | 54.244 | 2.847 |
| Bao phủ nhóm | đủ 38 nhóm | chỉ 13/38 nhóm |

**Hệ quả:** đưa mô hình học trên ảnh phòng thí nghiệm ra đồng thật → điểm **tụt mạnh**.

> **Câu nói hay cho hội đồng:**
> "Mô hình của chúng em giỏi nhìn 'lá trên nền trắng'. Ra đồng thật, lá nằm giữa cành, có bóng nắng loang, sâu bọ đứng chung — nên điểm giảm mạnh. Đây là **giới hạn thật của dữ liệu**, không phải lỗi kỹ thuật. Hướng phát triển đầu tiên của đồ án chính là: **tăng ảnh ngoài đồng**."

### 1.10. "Grad-CAM" — bản đồ nhiệt cho biết máy đang nhìn vào đâu

> Grad-CAM = vẽ **lớp phủ màu đỏ-vàng-xanh** lên ảnh lá, chỗ **màu đỏ/vàng nóng** là chỗ máy tính **đang tập trung nhìn**.

Tại sao hữu ích:
> Nếu vùng nóng **trùng với đốm bệnh** → mô hình nhìn đúng chỗ, đáng tin.
> Nếu vùng nóng **lệch ra nền/cành** → mô hình nhìn sai chỗ, độ tin cậy thấp.

**Lưu ý phải nói khi demo:** Grad-CAM là **gợi ý trực quan**, **không phải bằng chứng nhân quả**. Đồ án đã ghi rõ điều này.

### 1.11. "Flower" — công cụ điều phối mạng thật

> Flower là **phần mềm mở nguồn** làm vai trò "quản lý cuộc họp giữa 5 máy client và máy chủ" qua mạng thật.

Trong đồ án:
- Flower chạy thật: máy chủ ở `0.0.0.0:8089`, 5 client kết nối vào.
- Web hiển thị: **số tiến trình**, **số vòng đã gộp**, **chuỗi mã băm**.
- **Không đo điểm ở đây** — máy chủ demo không có ảnh nên client học trên ảnh nhiễu. Điểm ~1/38 là **đúng kỳ vọng**.

### 1.12. "Mã băm SHA-256" — con dấu chứng minh không bị thay đổi

> Mỗi file trọng số được "bấm" thành **1 chuỗi 64 ký tự** (ví dụ `49e644e6...caf4417c`). Chuỗi này là **vân tay** của file.
> Đổi **dù chỉ 1 byte** trong file → vân tay **đổi hoàn toàn**.

**Cách dùng trong đồ án (cực kỳ dễ ghi điểm):**
> Mỗi client **tự bấm** file trọng số của nó rồi **gửi kèm mã** lên máy chủ.
> Máy chủ **tự bấm lại** file vừa nhận và so 2 chuỗi:
> - **Trùng khớp từng ký tự** → dữ liệu truyền qua mạng **nguyên vẹn 100%**, không bị hỏng, không bị sửa lén.
> - **Khác** → cảnh báo.

**Nói cho hội đồng:** "Chúng em dùng SHA-256 để chứng minh dữ liệu truyền qua mạng không bị thay đổi. Đây là cơ chế bảo mật cơ bản, tương đương kiểm tra 'số vân tay' của file."

### 1.13. "BatchNorm" và "SCAFFOLD" — 2 từ có thể bị hỏi, chuẩn bị sẵn

| Từ | Nghĩa đời thường |
|---|---|
| **BatchNorm** | Một cơ chế bên trong mô hình giúp "đo lường" ổn định. Nhưng nó **ghi nhớ đặc điểm của dữ liệu ở nơi nó học**. Khi 5 nơi có dữ liệu khác nhau, phần "ghi nhớ" đó của mỗi nơi **khác nhau** → khi gộp lại sẽ **lệch**. Đây là một trong các nguyên nhân FedAvg suy giảm. |
| **SCAFFOLD** | Một **biến thể cải tiến của FedAvg**. Thay vì gửi trọng số thô, nó gửi thêm **"hướng sửa"** để bù cho việc client bị trôi. Ở α = 0,1, SCAFFOLD đạt macro-F1 **0,9008 ± 0,0157** (TB 3 seed) so với FedAvg **0,8829 ± 0,0034**; chênh này **không qua cổng thắng ghi trước** (mục 1.14), nên SCAFFOLD chỉ là mô hình **chọn để triển khai** theo tập kiểm định, **chưa chứng minh thắng FedAvg**. Mô hình đang chạy trên web là **SCAFFOLD α = 0,1, seed 42, vòng 40, macro-F1 0,9013**. |

### 1.14. "0/8" mà bạn thấy trong tài liệu — đây là gì?

> **Đây KHÔNG phải điểm thi, cũng không phải danh sách kiểm tra hệ thống.** Đây là **cổng thắng (gate) do đồ án TỰ ĐẶT TRƯỚC** khi có kết quả, dùng để xét xem thuật toán cải tiến có thật sự hơn FedAvg không.

**8 phép so** = 4 thuật toán (FedProx, FedBN, SCAFFOLD, MOON) × 2 mức lệch (α = 0,1 và α = 0,5), mỗi phép so với FedAvg trên **5 hạt giống** (42–46). Một phép so chỉ tính là **thắng** khi đủ cả ba điều kiện ghi trước:

1. **p_Holm ≤ 0,05**: có ý nghĩa thống kê (kiểm định t ghép cặp theo hạt giống, đã hiệu chỉnh Holm cho cả 8 phép).
2. **macro-F1 cao hơn FedAvg ít nhất 0,02** (tức 2 điểm phần trăm).
3. **Độ chính xác phần PlantDoc không giảm quá 0,02** (không đánh đổi ảnh ngoài đồng).

Kết quả: **0/8 phép so đạt**; cải tiến **SCAFFOLD-BN** (3 hạt giống) cũng **0/4**. Luật này nằm ở **chương 3, mục 3.3** trên web.

> **Câu nói cho hội đồng:**
> "Em đặt trước điều kiện thắng rồi mới chạy, và báo cáo cả khi thua: không thuật toán cải tiến nào vượt được FedAvg theo luật đó. Đây là kết quả âm nhưng trung thực, nó cho biết trong bối cảnh này dùng FedAvg thuần là hợp lý."

*(Hệ thống còn có một nguyên tắc riêng là **fail-closed**: thiếu bằng chứng như mã băm, quy trình, tập dữ liệu thì web **ẩn số liệu** thay vì hiện số nửa vời. Đó là cơ chế tự kiểm khác, không liên quan đến "0/8".)*

### 1.15. Các từ kỹ thuật khác nên biết (chỉ cần hiểu 1 dòng)

| Từ | Hiểu 1 dòng |
|---|---|
| **Top-1 / Macro-F1** | Xong rồi (mục 1.8). |
| **Khoảng tin cậy (CI)** | "Điểm này nằm trong khoảng 0,88–0,90 với 95% chắc chắn" — đo độ chắc chắn. |
| **McNemar** | Kiểm tra xem sự khác biệt giữa 2 mô hình có **thật sự đáng kể** hay chỉ là ngẫu nhiên. |
| **ECE** | Mô hình có **tự tin thái quá** không (nói 99% chắc thì có đúng 99% không). |
| **ImageNet / pretrained** | Mô hình **khởi đầu đã được huấn luyện sẵn** trên 1 triệu ảnh đa dạng → học nhanh hơn, đạt cao hơn từ đầu. |
| **MobileNetV3-Small** | Kiến trúc mô hình **rất nhẹ** (chạy được trên điện thoại). |
| **int8 / nén** | Nén mô hình cho nhỏ để truyền mạng nhanh. |
| **SHA-256** | Xong rồi (mục 1.12). |
| **AdamW / SGD** | 2 cách "chỉnh con số bên trong" khi học. AdamW mạnh hơn SGD ở đây. |
| **Seed 42** | "Số may mắn" cố định để mọi lần chạy cho kết quả giống nhau → ai cũng tái lập được. |
| **Holm** | Cách sửa sai số khi so nhiều cặp so sánh cùng lúc (để không "tình cờ" ra kết quả đẹp). |
| **ONNX / int8** | Xuất mô hình sang định dạng nhẹ để chạy được trên điện thoại. |
| **gRPC** | Cách "gọi" giữa các tiến trình qua mạng (mô phỏng mạng thật trên 1 máy). |
| **Fail-closed** | Thiếu bằng chứng thì **không hiện số**, thay vì hiện số cho có. |

---

## PHẦN 2 — TỪNG CON SỐ TRONG ĐỒ ÁN NGHĨA LÀ GÌ

### 2.1. Bảng "số chính" — đọc một lần là hiểu cả đồ án

Tập kiểm định = **4.613 ảnh** (4.344 ảnh PlantVillage + 269 ảnh PlantDoc).

| Cách học | Top-1 toàn tập | Macro-F1 | Top-1 chỉ PlantVillage | Top-1 chỉ PlantDoc (269 ảnh) |
|---|---|---|---|---|
| **Tập trung** (gom hết ảnh về 1 chỗ) | **96,86%** | **0,9629** | 99,49% | 54,28% |
| **FedAvg** (học liên kết, ảnh ở lại) | **91,16%** | **0,8832** | 93,85% | 47,58% |
| **SCAFFOLD** (biến thể cải tiến của FedAvg) | — | **0,9013** | — | — |
| **Học riêng** (5 nơi tự học) | **44,1% – 55,8%** | **0,2707 – 0,3671** | 45,3% – 57,7% | 21,2% – 27,9% |

**Đọc bảng này thành 3 câu nói:**

1. **"Gom hết ảnh về một chỗ"** → 96,86%. Đây là **mức trần**, không ai làm được tốt hơn trong cùng điều kiện. Nó là cái **thước đo** để so.
2. **"Học liên kết"** → 91,16%. Đánh đổi **5,7 điểm** so với gom hết ảnh, **đổi lại: ảnh không bao giờ rời chỗ**.
3. **"Tự học riêng"** → khoảng 50%. Không giao tiếp với nhau → mỗi nơi chỉ biết 20–27/38 bệnh.

### 2.2. "Đánh đổi 5,7 điểm" — nói như thế nào cho thuyết phục

> "FedAvg đạt 91,16% trên toàn tập; gom hết ảnh đạt 96,86%. Chênh **5,7 điểm phần trăm**. Đánh đổi này có giá trị không? Có — giá trị là **ảnh của trang trại không bao giờ rời trang trại**. Trong bài toán nông nghiệp thật, giá trị đó lớn hơn 5,7 điểm rất nhiều."

### 2.3. "Học chung thắng học riêng 35 điểm" — con số đắt giá nhất

> "Học chung 91,16%, học riêng tốt nhất 55,8%. Chênh **~35 điểm**. Và quan trọng: **càng lệch dữ liệu thì học chung càng thắng rõ** — từ +3,7 điểm (dữ liệu đồng đều) lên tới **+54,5 điểm** (dữ liệu rất lệch). Điều này chứng minh học liên kết **đặc biệt hữu ích đúng trong bối cảnh dữ liệu lệch** — tức là đúng bối cảnh nông nghiệp thật."

### 2.4. "Càng lệch thì FedAvg càng kém" — bảng quét theo α

| Mức lệch | α | Mỗi client có bao nhiêu/38 nhóm | FedAvg cách trần AdamW |
|---|---|---|---|
| Đồng đều | α = 100 | 38/38 (cả 5 client) | ~2,02 điểm % |
| Đồng đều | α = 10 | 38/38 | ~2,79 điểm % |
| Vừa | α = 1 | — | trong khoảng trên |
| Nặng | α = 0,5 | — | ~2,79 điểm % |
| **Rất nặng** | **α = 0,1** | **23 / 24 / 20 / 27 / 24** | **~7,93 điểm %** |

**Câu nói:**
> "Đồ án quét 5 mức độ lệch. Khi dữ liệu còn đồng đều, học phân tán gần như bằng gom hết ảnh — chỉ kém 2–2,8 điểm. Khi dữ liệu lệch nặng (α = 0,1, mỗi nơi chỉ có 20–27/38 nhóm), khoảng cách nhảy lên gần 8 điểm. Nói cách khác: **học liên kết chịu được lệch ở mức vừa, nhưng vỡ khi lệch quá nặng** — và đây là lý do đồ án còn thử SCAFFOLD để cải thiện."

### 2.5. "Vì sao lệch thì FedAvg suy giảm?" — 3 nguyên nhân (Q3)

| Nguyên nhân | Giải thích đời thường |
|---|---|
| **Cập nhật của các client chỉ theo hướng riêng** | Mỗi nơi học về một hướng khác nhau. Trung bình cộng của 5 hướng khác nhau = **loãng, không ai tiến được xa**. Độ tương đồng giữa hướng học của client và hướng học chung rơi từ **0,909** (α = 100) xuống **0,615** (α = 0,1). |
| **Lệch thống kê BatchNorm** | Mỗi nơi đo đặc trưng theo dữ liệu của riêng mình → các con số đo không cùng thước đo → gộp lại bị lệch. |
| **Thiếu lớp bệnh tại client** | Nơi không có ảnh bệnh X thì không học được X, đồng thời có thể "lấn" sang nhóm khác. |

### 2.6. Ba dạng lệch dữ liệu — đồ án phân ra 3 loại, không chỉ 1

| Dạng lệch | Mô tả | Mức ảnh hưởng FedAvg |
|---|---|---|
| **Lệch nhãn** (số lượng nhóm mỗi nơi khác nhau) | Nơi này có bệnh A, nơi kia không có | **Gây hại chính** |
| **Lệch số lượng** (một nơi nhiều ảnh, nơi khác ít) | Cân bằng giữa các client lệch | Gần như không làm FedAvg suy giảm thêm |
| **Lệch nguồn ảnh** (ảnh trong phòng vs ngoài đồng) | Chất lượng/nền ảnh khác nhau | Gần như không làm FedAvg suy giảm thêm |

**Câu nói (điểm hay, hội đồng thích):**
> "Đồ án không chỉ nói 'dữ liệu lệch thì tệ'. Nó **tách ra 3 dạng lệch** và đo riêng từng dạng. Kết quả: **chỉ lệch nhãn mới làm hại FedAvg** (độ lệch JS ≤ 0,00023), còn lệch số lượng và lệch nguồn ảnh gần như vô hại. Đây là phát hiện có giá trị thực tế: muốn cải thiện học liên kết thì phải tập trung vào **phân bổ nhãn**, không phải cân bằng số ảnh."

### 2.7. "Ngoài đồng" — con số đáng buồn nhưng đáng khen nhất

| Tập ảnh | Số ảnh | Centralized | FedAvg | Học riêng |
|---|---|---|---|---|
| PlantVillage (phòng thí nghiệm) | 4.344 | 99,49% | 93,85% | 45,3% – 57,7% |
| PlantDoc (ngoài đồng) | 269 | 54,28% | 47,58% | 21,2% – 27,9% |
| EXT-FINAL (hiện trường) | 440 | — | — | **mọi nhóm chỉ 10–17%** |

**Câu nói:**
> "Đây là hạn chế lớn nhất của đồ án và em nói thẳng: mô hình học trên ảnh phòng thí nghiệm thì ra đồng thật thì điểm tụt mạnh, kể cả xuống 10–17% ở bộ hiện trường. Nguyên nhân là mô hình học nền sạch, không quen nhiễu ngoài đồng. Hướng phát triển đầu tiên của đồ án là **bổ sung ảnh ngoài đồng**."

### 2.8. "0/8" và "SCAFFOLD-BN 0/4" — đọc đúng

> Đồ án **tự đặt ra cổng thắng** (gate) và dùng cho **8 phép so thuật toán** (4 thuật toán × 2 mức α, 5 hạt giống). Kết quả **0/8 đạt** — tức là **không thuật toán cải tiến nào vượt được FedAvg theo luật ghi trước** (p_Holm ≤ 0,05, macro-F1 hơn ≥ 0,02, PlantDoc không giảm quá 0,02). Đây là **kết quả khoa học**, không phải thất bại: đồ án chứng minh được **"học liên kết kiểu FedAvg là đủ tốt, các biến thể cải tiến chưa mang lại lợi ích rõ ràng trong bối cảnh này"**.
> Tương tự, SCAFFOLD-BN đạt **0/4** tiêu chí.

**Câu nói:**
> "Em cố tình đặt trước một bộ tiêu chí thắng và **báo cáo cả khi thua**. Kết quả là không có biến thể nào vượt cổng. Đây là kết quả có giá trị: nó cho biết **trong bối cảnh non-IID của bài toán này, dùng FedAvg thuần là lựa chọn hợp lý**, và nó ngăn đồ án này rơi vào bẫy 'cứ tinh chỉnh cho tốt rồi báo cáo'."

### 2.9. Nói về "độ tin cậy xác suất" (ECE) khi bị hỏi

> "Có một hiện tượng: mô hình **tự tin thái quá** trên ảnh ngoài đồng — nó nói 95% chắc chắn nhưng thực tế chỉ đúng 48%. Đồ án đo cái này bằng **ECE** và đã đề xuất cách hiệu chỉnh (temperature scaling) trên tập hiệu chỉnh riêng. Đây là đóng góp nhỏ nhưng thiết thực của đồ án cho người dùng nông nghiệp thật."

### 2.10. Tóm tắt "10 giây để nhớ"

| Nhớ | Số |
|---|---|
| Gom hết ảnh (không làm được thật) | **96,86%** |
| Học liên kết FedAvg (ảnh ở lại) | **91,16%** |
| Cải tiến SCAFFOLD (đang chạy trên web) | macro-F1 **0,9013** |
| Học riêng, không giao tiếp | **~50%** (macro-F1 0,27–0,37) |
| Ngoài đồng (PlantDoc) | **47,58%** (FedAvg) — hạn chế lớn nhất |
| Lợi ích học chung so với học riêng | **+35 điểm**, lên tới **+54,5 điểm** khi lệch nặng |
| Cổng thắng tự đặt | **0/8** (kết quả khoa học, không phải lỗi) |

---

## PHẦN 3 — THAO TÁC TRÊN WEB: TỪNG NÚT, TỪNG Ô, NHÌN VÀO ĐÂU

> Web có **8 mục** trên thanh trên cùng + 1 phụ lục ở chân trang. Mô hình: xanh dương = Tập trung, xanh lá = Học phân tán, cam = Học riêng.

### 3.0. Bản đồ tổng thể (in ra dán cạnh bàn cho dễ nhìn)

| Mục | Đường dẫn | Dùng để làm gì trong phần demo |
|---|---|---|
| **1. Giới thiệu** | `#gioi-thieu` | Mở lời: bài toán + 3 câu hỏi nghiên cứu + dải 3 số kết quả chính |
| **2. Dữ liệu** | `#du-lieu` | Mục 2.3: **bảng 38 nhóm × 5 client** — bằng chứng cứng cho Q2 |
| **3. Phương pháp** | `#phuong-phap` | Ba thẻ trụ cột (3 cách học) + 4 bước FedAvg + công thức gộp |
| **4. Kết quả** | `#ket-qua` | 7 tab con: Tổng hợp / Tập giữ riêng / Phân tích lỗi / Độ tin cậy / Ba cách nhận diện / Nén / Phân tán và tập trung |
| **5. Kết luận** | `#ket-luan` | Mục 5.1: **3 thẻ trả lời 3 câu hỏi nghiên cứu** |
| **Demo · Chẩn đoán ảnh** | `#chan-doan` | **Cảnh quan trọng nhất**: 1 ảnh, 3 cách trả lời cùng lúc |
| **Demo · Cộng đồng tham gia** | `#hoc-lien-ket` | Cơ chế FL chạy thật trong trình duyệt: ảnh ở lại máy |
| **Demo · Đo qua mạng** | `#flower` | Flower chạy thật + mã băm SHA-256 khớp từng bit |
| **Phụ lục kỹ thuật** | `#phu-luc` | Mục A (đối chiếu số), B (mã băm), C (hạng mục KT), D (chạy thử), E (trọng số) |

Nút **Nền tối / Nền sáng** ở góc trên bên phải: đổi giao diện. Khi in luôn dùng nền sáng.

---

### 3.1. Trang "1. Giới thiệu" (`#gioi-thieu`)

**Thấy gì:**
- Khung đầu: **đề tài** đầy đủ.
- Sơ đồ **FedAvg chuyển động một lượt** mỗi lần vào trang (máy chủ → 5 client → gộp lại). Nút **"Xem lại"** để xem lại. Tự tắt nếu hệ điều hành bật "giảm chuyển động".
- Mục **1.2**: **3 câu hỏi nghiên cứu** (dùng file này mục 0.3).
- Dải **3 số kết quả chính** ngay dưới.
- Mục **1.3**: kết quả chính đầy đủ.

**Cách trình bày (30 giây):**
> "Đây là đề tài của em: nhận diện bệnh trên cây trồng bằng học liên kết — dữ liệu ảnh không bao giờ rời khỏi nơi nó được tạo ra. Em xin trả lời 3 câu hỏi nghiên cứu: một là học liên kết có đạt gần bằng gom hết ảnh không, hai là học chung có hơn học riêng không, ba là mô hình học trong phòng có giữ được độ chính xác ngoài đồng không. Sơ đồ này là cách 5 cơ sở học chung mà không trao đổi ảnh."

---

### 3.2. Trang "2. Dữ liệu" (`#du-lieu`) — **QUAN TRỌNG NHẤT cho Q2**

**Cấu trúc:**
- **Mục 2.1–2.2**: hai nguồn ảnh (PlantVillage / PlantDoc) + ba tập dữ liệu.
  - **Tập học** 37.238 ảnh (35.123 PV + 2.115 PD) → chia cho 5 client.
  - **Tập kiểm định** 4.613 ảnh (4.344 PV + 269 PD) → **dùng cho MỌI so sánh, MỌI lựa chọn trong đề tài**.
  - **Tập hiệu chỉnh** 4.225 ảnh → chỉ dùng để hiệu chỉnh xác suất.
  - **Tập legacy** 11.015 ảnh → chỉ dùng ở bước kiểm thử cuối.
  - **Tập ngoài** 843 ảnh hiện trường → dùng để đo giới hạn ngoài đồng.
  - Tổng bản phát hành: 57.091 ảnh (54.244 PV + 2.847 PD); 61 ảnh PV + 6.059 ảnh PD bị loại vào **vùng cách ly** (không dùng huấn luyện).
- **Thẻ "18/38 nhóm có từ 90% ảnh trở lên nằm ở một client"** (mục 2.2).
- **Mục 2.3 "Dữ liệu của từng client"**:
  - 5 thẻ client: số ảnh **5.434 / 7.858 / 5.376 / 8.495 / 10.075**; số nhóm **23 / 24 / 20 / 27 / 24**.
  - Nút gập **"Xem bảng đầy đủ 38 nhóm × 5 client"** → bảng nhiệt.
  - Nút chuyển **"Số ảnh để học" ⇄ "Tỉ lệ nhận đúng"**.

**Cách trình bày (45 giây) — đây là cảnh thuyết phục nhất:**
> "Đây là bằng chứng có hệ thống. Bảng này có 38 bệnh (hàng) × 5 client (cột). Mỗi ô là số ảnh của client đó có về bệnh đó. Tôi đổi sang chế độ **'Tỉ lệ nhận đúng'** — cùng bảng đó nhưng giờ là tỉ lệ mô hình học riêng của client đó đoán đúng. Ở những ô **không có ảnh**, tỉ lệ **luôn bằng 0%**. Không phải mô hình học kém — là **không có dữ liệu để học**. Và thẻ phía trên cho thấy 18 trong 38 bệnh có từ 90% ảnh trở lên nằm ở đúng một client."

**Nếu bị hỏi "sao có ảnh trùng?"** → bảng đó ở **Phụ lục A → "Kiểm tra trùng ảnh"**: bản phát hành có **0 phần tử trùng**, và mọi cách chia client đều là tập con của tập học (tức không rò rỉ sang tập kiểm định).

---

### 3.3. Trang "3. Phương pháp" (`#phuong-phap`)

**Thấy gì:**
- **Ba thẻ trụ cột**: Centralized (xanh dương) / FedAvg (xanh lá) / Local-only (cam).
- **Thuật toán FedAvg: 4 bước** + **công thức gộp** \(w = \sum_k \frac{n_k}{n} w_k\).
- **Mục 3.3 Thuật toán chịu dữ liệu lệch và luật cổng thắng**: FedProx, SCAFFOLD, FedBN, MOON, SCAFFOLD-BN (mỗi cái một dòng); luật cổng thắng ghi trước (3 điều kiện: p_Holm ≤ 0,05; macro-F1 hơn FedAvg ≥ 0,02; PlantDoc không giảm quá 0,02); kết quả **0/8** và **SCAFFOLD-BN 0/4**.
- Mục 3.4 Thiết lập thí nghiệm: MobileNetV3-Small, 38 nhóm, khởi tạo ImageNet, 5 client, α = 0,1, seed 42, 40 vòng.
- Mục 3.5 Cách đánh giá: Top-1, Macro-F1, khoảng tin cậy, McNemar, hạt giống, kiểm định t ghép cặp + Holm, ECE.

**Cách trình bày (30 giây):**
> "Ba cột này là ba cách tổ chức học. Cột phân tán là cột em nghiên cứu. Công thức gộp là thứ duy nhất khác biệt: mỗi client trả về trọng số của mình, máy chủ lấy **trung bình có trọng số theo số ảnh** — ai nhiều ảnh hơn thì đóng góp nhiều hơn. Nếu chia đều 5 client thì mỗi cái 20%."

---

### 3.4. Trang "4. Kết quả" (`#ket-qua`) — 7 tab con

| Tab con | Nội dung | Dùng khi nào |
|---|---|---|
| **Tổng hợp** | 3 số lớn + biểu đồ + **bảng 7 mô hình** (Centralized AdamW, Centralized SGD, FedAvg, SCAFFOLD, 5 dòng Local-only) + lịch sử Centralized | **Cảnh C** — nơi có đầy đủ số để đọc |
| **Tập giữ riêng và thống kê** | Bảng kiểm thử cuối P6 **của nhóm huấn luyện** (PD-172, PD-463, PlantVillage legacy, EXT-FINAL; TB ± SD giữa các hạt giống) + 4 phép so Holm; đồ án **không tự chạy lại** trên các tập này (quy tắc test mở một lần) | Khi bị hỏi "số này có đẹp hơn thật không" |
| **Phân tích lỗi** | Nhóm bệnh PlantDoc, ma trận nhầm lẫn, dự đoán sai tự tin | Khi bị hỏi "sai ở đâu" |
| **Độ tin cậy xác suất** | ECE, hiệu chỉnh nhiệt độ | Khi bị hỏi "nói 95% chắc thật không" |
| **Ba cách nhận diện** | So 3 cách trên cùng tập, có chỉ số McNemar | Khi bị hỏi "khác biệt có thật không" |
| **Nén và lượng tử hóa** | Nén trọng số khi truyền, ONNX int8, đo độ trễ | Khi bị hỏi "truyền qua mạng tốn bao nhiêu" |
| **Phân tán và tập trung** | **Quét 5 mức α** + chứng minh truyền bit-chính-xác | **Cảnh D** — câu trả lời Q1 |

**Cách trình bày ở tab "Tổng hợp" (Cảnh C):**
> "Trên 4.613 ảnh kiểm định: **tập trung 96,86%** macro-F1 0,9629; **FedAvg 91,16%** macro-F1 0,8832; **SCAFFOLD macro-F1 0,9013**; **học riêng chỉ 0,27–0,37**. Nói cách khác: học phân tán đánh đổi **5,7 điểm** so với gom hết ảnh, và thu được **~35 điểm** so với tự học riêng."

**Nút chuyển nguồn ảnh "PlantVillage ⇄ PlantDoc"** trong tab Tổng hợp: đây là cách thể hiện Q3 mạnh nhất trên trang kết quả — bấm sang PlantDoc thì mọi cột số tụt mạnh.

---

### 3.5. Trang "5. Kết luận" (`#ket-luan`)

**Mục 5.1 — 3 thẻ trả lời 3 câu hỏi nghiên cứu** (đây là thứ **phải thuộc**):

| Thẻ | Tiêu đề | Nội dung cần nhớ |
|---|---|---|
| **Thẻ 1** | So với gom ảnh (Centralized) | FedAvg **−5,7 điểm** toàn tập; nhưng ở α = 100 → 0,5 chỉ kém **2,02 – 2,79 điểm**, chỉ kém rõ ở α = 0,1 (**7,93 điểm**) |
| **Thẻ 2** | So với học riêng (Local-only) | Lợi ích tăng dần theo độ lệch: **+3,71 điểm** (α = 100) → **+54,54 điểm** (α = 0,1) |
| **Thẻ 3** | Từ ảnh trong phòng sang ngoài đồng | **Không giữ được.** PlantDoc: FedAvg 47,58% so với 91,16% → **−43 điểm**. EXT-FINAL (440 ảnh): mọi nhóm **10–17%** |

**Mục 5.2** — hạn chế (có mục "Bảo vệ riêng tư mạnh hơn").
**Mục 5.3** — hướng phát triển + mục "Thuật toán chịu non-IID" (nhắc lại 0/8). Luật cổng thắng giải thích đầy đủ ở **chương 3, mục 3.3**.

**Cách trình bày (30 giây):**
> "Ba thẻ này là câu trả lời cho 3 câu hỏi nghiên cứu. Thẻ 1: học phân tán đánh đổi 5,7 điểm so với gom hết ảnh, nhưng khi dữ liệu còn đồng đều thì chỉ kém 2–2,8 điểm. Thẻ 2: học chung thắng học riêng, và càng lệch dữ liệu càng thắng rõ — tới 54,5 điểm. Thẻ 3: khi ra ngoài đồng thì độ chính xác không giữ được, và em nói thẳng đây là hạn chế lớn nhất."

---

### 3.6. Demo "Chẩn đoán ảnh" (`#chan-doan`) — **CẢNH QUAN TRỌNG NHẤT**

#### Bước 1: Chọn ảnh
- Lưới ảnh mẫu có sẵn **19 ảnh** (12 PlantVillage + 7 PlantDoc).
- **Các nút lọc (chip)**: `Tất cả` / `Nhận đúng cao` / `Nhận đúng trung bình` / `Nhận đúng thấp` / `PlantVillage` / `PlantDoc`.
  - Nghĩa: lọc theo **mức độ khó của ảnh** (độ khó được tính từ kết quả đã biết), không phải do người chấm.
- Nút **"Xem tất cả ảnh"** mở rộng lưới (mặc định chỉ hiện một phần).
- **Ảnh nên chọn**: `13-Potato_Early_blight-PD.jpg` (Potato — Early blight, ảnh ngoài đồng) — vì **Local-only sai, FedAvg/Centralized đúng** → đúng đường kết luận đồ án.

#### Bước 2: Chọn nhãn thật (quan trọng — nếu bỏ thì không có dấu ✓/✕)
- Ô **"Nhãn thật (nếu biết, để chấm đúng/sai)"** → chọn `Potato — Early blight`.
- Ô **"Loại cây (nếu biết)"** → chọn loại cây, để web tính chỉ số **"đúng loại cây"** (đúng cây, kể cả sai bệnh).
- Không chọn nhãn → web hiện "chưa biết nhãn thật" và **không chấm** → dễ bị hội đồng hỏi "sao không có dấu đúng sai".

#### Bước 3: Bấm nút
- Nút lớn **"Chẩn đoán bằng cả 3 cách"** (`#btn-diagnose`) → chạy **3 mô hình song song**, đợi **10–20 giây**.
- Nút nhỏ **"Tổng hợp các mô hình"** (`#btn-all-models`) → mở hộp thoại bảng **7 mô hình** (Centralized / FedAvg / SCAFFOLD / 5 Local-only) trên cùng ảnh.
- Nút **"In kết quả"** → in ra giấy (tiện cho HĐ).

#### Bước 4: Đọc kết quả (3 tab)
| Tab | Dùng để nói gì |
|---|---|
| **Local only** | Dòng tiêu đề **"x/5 client nhận đúng nhóm thật"** + khối *"Vì sao các client khác nhau"* — web **tự nêu client nào có 0 ảnh** của nhóm này. **Đây là mảnh ghép quan trọng nhất.** |
| **PlantVillage** | Mô hình tham chiếu (mô hình ngoài, đã được chấm lại trên chính tập kiểm định của đồ án). |
| **Cộng đồng** | Phiên bản cộng đồng mới nhất. |

#### Bước 5: Grad-CAM (tuỳ chọn)
- Nút xoay **"Ảnh gốc" ⇄ "Vùng mô hình nhìn"** → lớp phủ màu đỏ-vàng-xanh.
- **Phải nói:** "Grad-CAM là **gợi ý trực quan**, giúp xem máy đang nhìn vào đốm bệnh hay nền/cành. Nó là **chỉ dấu trực quan**, không phải bằng chứng nhân quả."

#### Câu dẫn Cảnh A (viết sẵn, đọc khi quay):
> "Đây là một ảnh ngoài đồng, nhóm Potato — Early blight. Ở thẻ Local only, em chọn luôn nhãn thật để web chấm giúp. Kết quả: chỉ **2/5 client** đoán đúng. Lý do web tự nêu ngay dưới đây — những client còn lại **không có ảnh nào** của nhóm bệnh này trong dữ liệu của họ, nên về nguyên tắc họ không thể nhận ra. Bấm 'Tổng hợp các mô hình' để thấy cùng ảnh này đi qua Centralized, FedAvg, SCAFFOLD và cả 5 mô hình cục bộ."

---

### 3.7. Demo "Cộng đồng tham gia" (`#hoc-lien-ket`)

**3 thẻ ý đầu trang** (chỉ vào, đọc nhanh):
1. "**Ảnh ở lại máy bạn**"
2. "**Chỉ gửi trọng số lớp cuối** (38.950 tham số, ~156 KB)"
3. "**Máy chủ gộp khi đủ người**"

**Khung "Tham gia bằng mã" — 4 bước:**
1. Nhập mã (do người tổ chức phát) → bấm **"Tham gia"**
2. Gán nhóm bệnh cho từng ảnh (có nút **"Gán cho ảnh chưa có nhóm"** và **"Xóa hết ảnh"**)
3. Bấm **"Huấn luyện trên máy này"** — trình duyệt tự học lớp cuối
4. Bấm **"Gửi trọng số lên máy chủ"** — chỉ gửi ~156 KB
5. Nút **"Rời phiên"** để thoát

**Lưu ý quan trọng:** tính năng này **cần mã tham gia do người quản trị phát** và **chỉ chạy khi máy chủ có sẵn artifact**. Trong phần trình bày chỉ nói về **cơ chế**, không cần chạy thật.

**Câu dẫn Cảnh F:**
> "Ở trang cộng đồng, ảnh không bao giờ rời máy người dùng; trình duyệt tự học lớp cuối và chỉ gửi 38.950 tham số, tức khoảng 156 KB. Em trình bày cơ chế này; phần chạy thật cần mã tham gia do người tổ chức phát nên em không chạy trong video."

---

### 3.8. Demo "Đo qua mạng" (`#flower`) — bằng chứng mạnh nhất về kỹ thuật

**Cấu trúc trang:**
- Mục gập **"Phiên thử có sẵn trên máy chủ web"** → nút **"Chạy kiểm chứng ngay (khoảng 30 giây)"**.
  - Nếu web yêu cầu quyền quản trị → đăng nhập ở `/quan-tri` rồi quay lại. **Không muốn đăng nhập thì bỏ qua bước này**, dùng bằng chứng đã lưu.
- Mục gập **"Phiên đã lưu"** (bằng chứng có sẵn, không cần đăng nhập):
  - **Bảng "Chuỗi mã băm khớp đến checkpoint"** → mã băm đầu vào vòng r+1 = mã băm sau gộp vòng r.
  - Ô **"Trọng số gửi đúng từng bit"** → số lượt so sánh đạt / không đạt.
  - Ô **"Thử cố tình sai" → "Bị loại"** → mô phỏng client gửi trọng số sai; máy chủ phát hiện qua mã băm và loại bỏ cập nhật đó.
  - Bảng **từng vòng**: số client, điểm, thời gian, mã băm.

**Câu dẫn Cảnh G:**
> "Ở trang đo qua mạng, em chạy một phiên Flower ngay bây giờ. Máy chủ **tự tính lại mã băm** trọng số vừa nhận và so với mã băm client khai; các lượt so đều khớp, tức trọng số đến máy chủ không sai một bit. Khi em mô phỏng một client cố tình gửi sai, máy chủ phát hiện qua mã băm và **loại bỏ** cập nhật đó."

**Phải nói trước khi bấm "Chạy kiểm chứng":**
> "Phiên này **không đo độ chính xác** — máy chủ demo không có ảnh nên client học trên ảnh nhiễu. Nó chỉ chứng minh **điều phối và phép gộp chạy đúng**."

---

### 3.9. Phụ lục kỹ thuật (`#phu-luc`) — vào từ **chân trang**

| Mục | Chứa gì | Dùng khi bị hỏi |
|---|---|---|
| **A. Kiểm chứng số liệu** | Đối chiếu kết quả suy luận (khớp tuyệt đối), chấm lại tập giữ riêng, **kiểm tra trùng ảnh** (0 phần tử trùng) | "Số này có bị nhập tay không?" / "Dữ liệu có rò không?" |
| **B. Nguồn gốc mô hình** | Mã băm SHA-256 của mô hình, dữ liệu, phân hoạch | "Mô hình này có đúng là cái em báo cáo không?" |
| **C. Hạng mục kỹ thuật** | Kèm lệnh vận hành | "Em làm thêm gì ngoài lý thuyết?" |
| **D. Kiểm thử hệ thống** | Nút **"FedAvg qua Flower · 5 client"** / **"Centralized (thử nhanh)"** → bấm **"Bắt đầu"** | "Hệ thống có chạy thật không?" |
| **E. Trọng số mô hình** | Danh sách file trọng số và cách chạy | "Mô hình lưu ở đâu?" |

**Mục D — các nút cần biết:**
- Nút chuyển chế độ: **"FedAvg qua Flower · 5 client"** (mặc định) ↔ **"Centralized (thử nhanh)"**.
- Ô **"Mức lệch dữ liệu giữa các client (Dirichlet α, càng nhỏ càng lệch)"**: `IID (α = 100)` / `Vừa (α = 1,0)` / **`Nặng (α = 0,1)`** (mặc định).
- Ô **"Kiểm tra cập nhật"**: `Chỉ ghi nhận — vẫn gộp cập nhật đáng ngờ` ↔ `Loại bỏ — không gộp cập nhật đáng ngờ`.
- Ô **"Địa chỉ máy chủ Flower"** mặc định `127.0.0.1:8089`; **"Số client"** cố định = 5 (đã khóa).
- Nút **"Bắt đầu"** → sơ đồ máy chủ + 5 client sáng lên, thanh tiến trình chạy, bảng "Theo tiến trình" hiện **số tiến trình Python** và **mã băm mô hình chung**.
- Nút **"Dừng tiến trình"** → dừng toàn bộ tiến trình web tạo ra.

**Cảnh H — lời dẫn:**
> "Đây là bấm nút huấn luyện thật trên máy chủ: 6 tiến trình Python trao đổi trọng số qua gRPC ngay trên máy chủ. Em xin nói rõ trước: mô hình học trên ảnh nhiễu nên độ chính xác ở mức đoán ngẫu nhiên 1/38 là **đúng kỳ vọng** — phần được chứng minh là **tính toán và điều phối**, không phải độ chính xác."

---

### 3.10. Bảng tra cứu nhanh "hội đồng hỏi gì → mở ở đâu"

| Hội đồng hỏi | Mở | Chỉ vào ô nào |
|---|---|---|
| "Mục tiêu đồ án là gì?" | `#gioi-thieu` | Mục **1.2** (3 câu hỏi nghiên cứu) |
| "Ba cách học khác nhau chỗ nào?" | `#phuong-phap` | 3 thẻ trụ cột + **công thức gộp** |
| "Số 96,86% / 91,16% / 0,27–0,37 ở đâu?" | `#ket-qua` → Tổng hợp | Bảng mục 4.1 |
| "Chênh bao nhiêu so với tập trung?" | `#ket-luan` → 5.1 | **Thẻ 1** |
| "Học chung hơn tự học riêng không?" | `#ket-luan` → 5.1 | **Thẻ 2** |
| "Ngoài đồng thì sao?" | `#ket-luan` → 5.1 | **Thẻ 3** |
| "Vì sao Local-only kém? Chứng cứ?" | `#du-lieu` → 2.3 | Bảng 38 nhóm × 5 client → nút **"Tỉ lệ nhận đúng"** → ô 0% |
| "Mỗi client học bao nhiêu nhóm?" | `#du-lieu` → 2.3 | Thẻ 5 client (23/24/20/27/24 nhóm) |
| "Càng lệch thì sao?" | `#ket-qua` → Phân tán và tập trung | Biểu đồ quét 5 mức α |
| "0/8 phép so là gì?" | `#phuong-phap` → 3.3 (luật); `#ket-luan` → 5.3 (nhắc lại) | Mục 3.3 "Luật cổng thắng"; mục "Thuật toán chịu non-IID" |
| "Số có bị nhập tay không?" | `#phu-luc` → A | "Đối chiếu kết quả suy luận" + "Kiểm tra trùng ảnh" |
| "Dữ liệu có bị rò rỉ không?" | `#phu-luc` → B | Mã băm SHA-256 của mô hình, dữ liệu, phân hoạch |
| "Ảnh có rời máy không?" | `#hoc-lien-ket` | 3 thẻ ý đầu trang |
| "Flower có chạy thật không?" | `#flower` | "Chuỗi mã băm khớp đến checkpoint" + "Trọng số gửi đúng từng bit" |
| "Bảo mật riêng tư thế nào?" | `#ket-luan` → 5.2 | Hạn chế "Bảo vệ riêng tư mạnh hơn" |
| "Còn làm được gì nữa?" | `#phu-luc` → C | "Hạng mục kỹ thuật" |

---

### 3.11. Những câu hỏi khó đã có sẵn câu trả lời

| Câu hỏi | Trả lời ngắn (nói tự nhiên) |
|---|---|
| "Số trên demo có dùng trong báo cáo không?" | "Không. Demo chạy CPU, ảnh ít, vòng ít, mô hình khởi từ ImageNet nên chỉ chứng minh hệ thống. **Số báo cáo là các run 40 vòng trên GPU, đo trên 4.613 ảnh kiểm định**." |
| "Tại sao 5 client mà báo cáo nói 5 cơ sở?" | "5 client là 5 phân vùng của cùng một bộ ảnh — **mô phỏng non-IID**, không phải 5 nông hộ thật. Nhóm đã kiểm chứng tương đương trên Flower: FedAvg 40 vòng khớp từng bit ở 3/3 hạt giống." |
| "Demo có làm giảm số liệu không?" | "Không. Web đọc số từ registry đã kiểm SHA-256 của checkpoint và manifest; **sai một byte là ẩn số (fail-closed)**. Nhóm đã chấm lại 4.613 ảnh trên CPU: **14/14 phép so khớp tuyệt đối** với số công bố." |
| "Sao điểm ngoài đồng thấp thế?" | "Vì mô hình học trên ảnh lá cắt trên nền sạch. Ra đồng thật có cành, nắng, bóng râm, sâu bọ. Đây là **hạn chế thật của dữ liệu**, không phải lỗi kỹ thuật. Hướng phát triển đầu tiên là **tăng ảnh ngoài đồng**." |
| "Có cách nào giữ được riêng tư mà vẫn chính xác không?" | "Có — đó là hướng phát triển: thêm nhiễu vào trọng số (differential privacy) hoặc mã hóa cập nhật, đánh đổi thêm một ít điểm. Đồ án đã nêu trong mục hạn chế và hướng phát triển." |
| "Có nên dùng mô hình to hơn không?" | "Bài toán này ưu tiên **chạy được trên điện thoại tại hiện trường**, nên MobileNetV3-Small là lựa chọn có chủ đích. Đồ án có bảng nén và lượng tử hóa int8 để đo chi phí truyền." |
| "Vì sao FedAvg vẫn thua gom hết ảnh?" | "Vì mỗi client chỉ có 20–27/38 nhóm, các cập nhật của họ chỉ theo hướng riêng nên trung bình cộng bị loãng — độ tương đồng hướng rơi từ 0,909 xuống 0,615. Thêm lệch BatchNorm và thiếu lớp tại client." |

---

### 3.12. 5 lỗi tai thường gặp khi demo — và cách tránh

| Lỗi | Biểu hiện | Cách tránh |
|---|---|---|
| **Quên chọn nhãn thật** | Web không hiện dấu ✓/✕ | Chọn nhãn **trước khi** bấm "Chẩn đoán bằng cả 3 cách" |
| **Đợi quá lâu** | Nghĩ web treo | Nói: "Bảy mô hình chạy song song trên CPU, em đợi khoảng 15 giây." |
| **Bấm "Chạy kiểm chứng" mà không đăng nhập** | Web báo cần quyền | Đăng nhập ở `/quan-tri` trước, hoặc bỏ qua dùng bằng chứng đã lưu |
| **Upload ảnh từ máy lúc quay** | Mất thời gian, chọn nhầm file | Dùng ảnh mẫu có sẵn (`13-Potato_Early_blight-PD.jpg`) |
| **Giải thích số demo là số báo cáo** | Hội đồng bắt lỗi | Luôn nói câu chốt: "Số báo cáo là đo offline trên 4.613 ảnh kiểm định; demo chỉ chứng minh hệ thống chạy đúng." |

---

## PHẦN 4 — 30 GIÂY TỰ KIỂM TRƯỚC KHI LÊN

- [ ] Mở được 5 tab: `#gioi-thieu`, `#du-lieu`, `#ket-qua`, `#chan-doan`, `#flower`
- [ ] Tab "Tổng hợp" ở `#ket-qua` vẽ được biểu đồ (không trắng)
- [ ] Bảng 38 nhóm × 5 client ở `#du-lieu` mở được, nút "Tỉ lệ nhận đúng" bấm được
- [ ] Ở `#chan-doan`: bấm ảnh `13-Potato_Early_blight-PD.jpg` → chọn nhãn thật → bấm "Chẩn đoán bằng cả 3 cách" → **thử trước 1 lần để biết chờ bao lâu**
- [ ] Ở `#flower`: mục gập "Phiên đã lưu" mở được, thấy bảng mã băm
- [ ] Đăng nhập quản trị ở `/quan-tri` (nếu muốn chạy phiên kiểm chứng)
- [ ] Tắt thông báo trình duyệt, ẩn thanh đánh dấu, tắt trình chiếu slide
- [ ] Mạng ổn định, **không dùng VPN/WARP**
- [ ] Trình duyệt ở 100%, **không toàn màn hình** (để giữ thanh điều hướng trong khung hình)
- [ ] **Đọc lại Phần 0 và Phần 2.10** — đó là phần hội đồng hỏi nhiều nhất

---

## PHẦN 5 — MỘT TRANG TÓM TẮT (IN RA CẮT RA BÀN)

**Đồ án làm gì:** Nhận diện bệnh trên 38 nhóm cây trồng bằng **học liên kết** — dữ liệu ảnh **không bao giờ rời khỏi nơi nó được tạo ra**.

**Ba cách học:**
- **Tập trung**: gom hết ảnh về 1 chỗ → 96,86%. Tốt nhất nhưng vi phạm điều kiện bài toán.
- **Phân tán (FedAvg)**: ảnh ở lại, chỉ gửi trọng số và gộp có trọng số → 91,16%.
- **Học riêng**: 5 nơi tự học, không giao tiếp → ~50% (macro-F1 0,27–0,37).

**Ba câu hỏi nghiên cứu:**
1. FedAvg gần tập trung không? → **Có, khi dữ liệu đồng đều** (kém 2–2,8 điểm); lệch nặng thì kém ~8 điểm.
2. Học chung hơn học riêng không? → **Có, +35 điểm**, lệch nặng thì **+54,5 điểm**.
3. Giữ được độ chính xác ngoài đồng không? → **Không** (47,58% trên PlantDoc, 10–17% hiện trường). **Hạn chế lớn nhất.**

**Bằng chứng kỹ thuật:** SHA-256 khớp từng bit · Flower chạy thật 5 client · 14/14 phép so khớp tuyệt đối · fail-closed (thiếu bằng chứng thì ẩn số) · cổng thắng tự đặt 0/8 → báo cáo cả kết quả âm.

**Câu chốt trước hội đồng:**
> "Các con số em vừa trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định. Phần demo này chỉ chứng minh **hệ thống chạy đúng**: điều phối, phép gộp, và việc trọng số truyền qua mạng không sai một bit."

