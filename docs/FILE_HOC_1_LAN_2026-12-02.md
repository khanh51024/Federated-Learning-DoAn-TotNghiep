# FILE HỌC 1 LẦN — Federated Learning trên cây trồng (bảo vệ đồ án)

> **Cách dùng:** Đọc file này **một lần, từ đầu đến cuối** (khoảng 45–60 phút). Xong là bạn nắm được toàn bộ đồ án, mọi con số, mọi nút trên web, và kịch bản quay video.
> Đây là file **duy nhất** cần đọc. Mọi tài liệu khác trong `docs/` chỉ là nguồn tra cứu sâu khi hội đồng hỏi cụ thể.
>
> Ngày lập: 02/12/2026 · Nguồn số liệu: `artifacts/registry.json` (đã đối chiếu), `docs/KE_HOACH_BAO_VE_2026-12-02.md`, `docs/CAU_HOI_BAO_VE_2026-10-19.md`

---

# MỤC 0 — MỞ ĐẦU: ĐỒ ÁN NÀY LÀM CÁI GÌ (5 PHÚT)

## 0.1. Câu chuyện

Ở Việt Nam có hàng trăm trang trại trồng cam, khoai tây, cà chua, hành, và nhiều viện nghiên cứu. Mỗi nơi có máy tính và điện thoại chụp được ảnh lá cây bị bệnh. Ai cũng muốn biết "lá này bị bệnh gì?" để kịp thuốc.

Nhưng **không ai muốn gửi ảnh cho người khác**:
- Ảnh là **tài sản riêng** của trang trại (dữ liệu kinh doanh, có giá trị thương mại).
- Gửi hàng chức nghìn ảnh qua Internet tốn băng thông, mất mạng là mất trắng dữ liệu.
- Sợ bị lấy ảnh dùng vào việc khác mà không hỏi.

**Cách vốn vẩn:** Gom hết ảnh về một máy chủ → dạy một mô hình duy nhất. Giải quyết được bài toán, nhưng **vi phạm đúng cái rào cản** ở trên.

**Cách đồ án này giải quyết:** **Ảnh cứ nằm tại chỗ. Chỉ có "bài học" (số học của mô hình) di chuyển.**

> **"Học Liên Kết" (Federated Learning)** — tên nghe khó, ý nghĩa thì: **Dữ liệu đi, tri thức về dữ liệu đi.** Ngược với cách truyền thống.

## 0.2. Nói đồ án trong 1 câu (dùng câu này để mở lời)

> "Đồ án xây dựng và đánh giá một hệ thống **học liên kết** để nhận diện bệnh trên cây trồng từ 38 nhóm lá khác nhau, trong đó **dữ liệu ảnh không bao giờ rời khỏi nơi nó được tạo ra**, và hệ thống đã được kiểm chứng bằng **mã băm SHA-256**, **chạy thật với Flower**, và **báo cáo đầy đủ cả kết quả xấu**."

## 0.3. Ba câu hỏi nghiên cứu (hội đồng chắc chắn hỏi 3 câu này)

| # | Câu hỏi | Trả lời ngắn | Ở đâu trên web |
|---|---|---|---|
| **Q1** | FedAvg đạt gần bằng cách gom hết ảnh về một chỗ (Centralized) không? | **Có, khi dữ liệu các nơi đồng đều.** Chênh chỉ ~2–2,8 điểm %. Lệch nặng (α = 0,1) thì chênh ~8 điểm %. | Chương 1 mục 1.3; Chương 5 mục 5.1 |
| **Q2** | Học chung có tốt hơn học riêng (Local-only) không? | **Có, và càng lệch dữ liệu càng thắng rõ.** +3,71 điểm % (đồng đều) → **+54,54 điểm %** (rất lệch). | Chương 5 mục 5.1; Demo Chẩn đoán |
| **Q3** | Mô hình học chủ yếu từ ảnh trong phòng có giữ được độ chính xác ngoài đồng không? | **Không.** PlantDoc: 47,58% so với 91,16% → **−43 điểm**. Bộ hiện trường: mọi nhóm chỉ 10–17%. **Đây là hạn chế lớn nhất.** | Chương 5 mục 5.1 (thẻ 3); Chương 4 mục 4.1 |

## 0.4. "Kết quả xấu" là ĐỨNG ĐẮN, không phải thất bại

Nói trước khi hội đồng hỏi:

> "Mô hình học trên ảnh phòng thí nghiệm đạt ~96,86%. Nhưng ra ngoài đồng thật chỉ còn ~54% (tập trung) / ~48% (FedAvg) / ~21–28% (học riêng). Đây **không phải lỗi của đồ án** — đây là kết quả trung thực mà phần lớn đồ án giấu đi. Đồ án của em (1) nói thẳng giới hạn này, (2) đo đoán nó, (3) chỉ ra nguyên nhân."

---

# MỤC 1 — MỌI KHÁI NIỆM (ĐỌC PHẦN NÀY ĐỂ HIỂU VÌ SAO CÓ SỐ)

## 1.1. "Mô hình" là gì?

> Mô hình = **một cái máy tính nhỏ đã được dạy nhận diện lá cây**. Giống cái "bộ não nhân tạo" gồm hàng triệu **con số** (gọi là trọng số). Ban đầu các con số này **ngẫu nhiên** — máy chưa biết gì cả.

Trong đồ án: **MobileNetV3-Small**, **1.556.806 tham số**, đầu ra **38 nhóm**, khởi tạo từ **ImageNet** (đã học sẵn 1 triệu ảnh đa dạng → học nhanh hơn, đạt cao hơn từ đầu). Chọn mô hình nhẹ vì bài toán hướng tới **chạy được trên điện thoại tại hiện trường**.

## 1.2. "Dữ liệu" và "nhãn"

> Mỗi ảnh lá cây là **một dòng dữ liệu**: ảnh + **nhãn** (câu trả lời đúng, ví dụ "Cam — vàng da cam").
> Tập hàng nghìn ảnh kèm nhãn = "bộ dữ liệu". Nhà khoa học dày công gán nhãn.

**38 nhóm** = cây × tình trạng. Ví dụ: "Cam — vàng da cam", "Khoai tây — mục sương", "Cà chua — đốm vi khuẩn", "Dâu tây — lá khỏe".

## 1.3. "Huấn luyện" = học

1. Cho mô hình xem **1 ảnh**
2. Mô hình **đoán**
3. **So sánh** với nhãn đúng → sai thì "điểm" trừ
4. **Tinh chỉnh lại các con số** bên trong theo hướng đoán đúng hơn
5. Lặp lại hàng chục nghìn lần

> Giống học sinh làm bài tập — làm sai thì biết sai ở đâu, sửa lại, làm tiếp.

## 1.4. "Epoch" và "round" — dùng khi demo Flower

| Từ | Nghĩa đời thường |
|---|---|
| **epoch** (vòng lượt) | Quét **qua hết một lần** tập ảnh của nơi đó. Giống "học hết một chương sách". |
| **round** (vòng) | Một lần **gửi mô hình xuống → 5 nơi học → gửi kết quả lên → gộp**. Giống "một đợt học chung của cả lớp". |

Đồ án: **40 vòng**, mỗi vòng mỗi nơi học **1 epoch**. Flower chỉ để **kiểm chứng cơ chế chạy thật**, không dùng để đo điểm.

## 1.5. "Trọng số" — thứ đi duyển, không phải thứ đi với

> Trọng số = **mấy con số bên trong mô hình**. Kích thước mô hình ≈ vài MB.

**Điểm mấu chốt của Federated Learning:**
> **Ảnh = nặng** (vài trăm KB–MB mỗi ảnh, hàng chục nghìn ảnh). **Trọng số = nhẹ** (vài MB cho CẢ mô hình).
> Nên gửi "trọng số" qua mạng rẻ hơn gửi "ảnh" cực kỳ nhiều lần. Đó là lý do kỹ thuật của toàn bộ đồ án.

## 1.6. "Non-IID" — khái niệm quan trọng nhất

**IID** = dữ liệu giống nhau ở mọi nơi (lý tưởng).
**Non-IID** = mỗi nơi có dữ liệu **khác nhau**.

> Ví dụ thật:
> - Trang trại Đà Lạt trồng khoai tây & cà chua → chỉ có bệnh khoai tây/cà chua.
> - Trang trại Tiền Giang trồng cam, quýt → chỉ có bệnh cam.
> - Trang trại Đắk Lắk trồng cà phê → lại một nhóm khác.

**Hệ quả trong đồ án (ý chính của toàn bộ đồ án):**
- Mỗi nơi chỉ biết **20–27 trong 38** bệnh.
- Có **18/38 nhóm** có từ **90% ảnh trở lên nằm ở đúng một nơi**.
- Nơi **không có ảnh** của bệnh X → mô hình học riêng của nơi đó **chắc chắn không nhận ra** bệnh X (điểm = **0%**).

## 1.7. "Dirichlet α" — cách mô phỏng dữ liệu lệch (siêu đơn giản)

> **α = 100** (hoặc 10): dữ liệu **gần như đồng đều** — mỗi nơi có đủ 38/38 nhóm, ảnh chia đều.
> **α = 0,1**: dữ liệu **rất lệch** — mỗi nơi chỉ có 20–27/38 nhóm, ảnh dồn lệch hẳn.

Đồ án thử nghiệm **5 mức α ∈ {100; 10; 1; 0,5; 0,1}**.

**Câu chuyện để giải thích cho thầy cô:**
> "α là 'độ méo' của dữ liệu. α càng nhỏ thì dữ liệu càng bị dồn cục, giống thực tế nông nghiệp Việt Nam — mỗi vùng trồng cây gì là chỉ gặp bệnh của cây đó."

## 1.8. "Top-1" và "Macro-F1" — hai cách chấm điểm

**Top-1:**
> Cho 100 lá cây vào. Mô hình đoán ra "bệnh A" cho lá thứ nhất — đúng là bệnh A thì được điểm.
> **Điểm Top-1 = số lá đoán đúng trong 100 lá.**
> Ưu: dễ hiểu, giống điểm thi.
> Nhược: **bệnh nào nhiều ảnh thì chiếm điểm nhiều**. Ví dụ "Cam — vàng da cam" có 3.595 ảnh, "Khoai tây — khỏe" chỉ 108 ảnh (chênh 33 lần).

**Macro-F1:**
> Chấm điểm **riêng cho từng bệnh**, rồi lấy **trung bình cộng** của tất cả bệnh.
> Bệnh có 10 ảnh hay 3.000 ảnh → **coi trọng ngang nhau**.

**Cách giải thích ngắn:**
> "Top-1 giống chấm điểm thi tổng — bài dễ (nhiều ảnh) kéo điểm lên, bài khó bị chìm. Macro-F1 giống chấm điểm trung bình từng môn — môn nào cũng phải giỏi. Vì dữ liệu lệch mạnh giữa các bệnh, đồ án luôn báo **cả hai**, và tách riêng kết quả theo nguồn ảnh."

## 1.9. "PlantVillage" và "PlantDoc" — hai nguồn ảnh (điểm hay bị hỏi)

| | **PlantVillage** | **PlantDoc** |
|---|---|---|
| Chụp ở đâu | Phòng thí nghiệm, nền xám/đen sạch | Ngoài đồng, nhiều nhiễu |
| Trong ảnh có gì | Một chiếc lá đã cắt, ngắn | Cả cành cây, nắng, sâu bọ, bóng râm |
| Số ảnh trong bản phát hành | 54.244 | 2.847 |
| Bao phủ nhóm | đủ 38 nhóm | chỉ 13/38 nhóm |

**Hệ quả:** mô hình học trên ảnh phòng thí nghiệm → điểm ngoài đồng **tụt mạnh**.

> **Câu nói hay:**
> "Mô hình của chúng em giỏi nhìn 'lá trên nền trắng'. Ra đồng thật, lá nằm giữa cành, có bóng nắng loang, sâu bọ đứng chung — nên điểm giảm mạnh. Đây là **giới hạn thật của dữ liệu**. Hướng phát triển đầu tiên của đồ án chính là: **tăng ảnh ngoài đồng**."

## 1.10. "Grad-CAM" — bản đồ nhiệt cho biết máy đang nhìn vào đâu

> Lớp phủ **màu đỏ-vàng-xanh** lên ảnh lá. Chỗ **đỏ/vàng nóng** = chỗ máy tính **đang tập trung nhìn**.

Nếu vùng nóng **trùm với đốm bệnh** → mô hình nhìn đúng chỗ. Nếu **lệch ra nền/cành** → mô hình nhìn sai chỗ.

**Phải nói:** Grad-CAM là **gợi ý trực quan**, **không phải bằng chứng nhân quả**.

## 1.11. "Flower" — công cụ điều phối mạng thật

> Flower là **phần mềm mở nguồn** làm vai trò "quản lý cuộc họp giữa 5 máy client và máy chủ" qua mạng thật.

Trong đồ án:
- Flower chạy thật: máy chủ `0.0.0.0:8089`, **5 client** kết nối vào, trao đổi qua **gRPC**.
- Web hiển thị: **số tiến trình**, **số vòng đã gộp**, **chuỗi mã băm**.
- **Không đo điểm ở đây** — máy chủ demo không có ảnh nên client học trên ảnh nhiễu. Điểm ~1/38 là **đúng kỳ vọng**.

## 1.12. "SHA-256" — con dấu chứng minh không bị thay đổi

> Mỗi file trọng số được "bấm" thành **1 chuỗi 64 ký tự** (ví dụ `49e644e6…caf4417c`). Chuỗi này là **vân tay** của file.
> Đổi **dù chỉ 1 byte** → vân tay **đổi hoàn toàn**.

**Cách dùng trong đồ án (cực kỳ dễ ghi điểm):**
> Mỗi client **tự bấm** file trọng số của nó rồi **gửi kèm mã** lên máy chủ.
> Máy chủ **tự bấm lại** file vừa nhận và so 2 chuỗi:
> - **Trùng khớp từng ký tự** → dữ liệu truyền qua mạng **nguyên vẹn 100%**.
> - **Khác** → cảnh báo / loại bỏ cập nhật đó.

Đã đo: **2.400 lượt hash hai chiều trên 6 run Flower** (mỗi run 40 vòng × 5 client) → **tất cả đạt**. Sai lệch gộp lớn nhất mỗi run: từ **2,98e-08** đến **2,38e-07** (mức làm tròn số thực).

## 1.13. "BatchNorm", "SCAFFOLD" và 3 thuật toán còn lại — có thể bị hỏi

| Từ | Nghĩa đời thường |
|---|---|
| **BatchNorm** | Cơ chế bên trong mô hình giúp "đo lường" ổn định. Nhưng nó **ghi nhớ đặc trưng của dữ liệu ở nơi nó học**. 5 nơi có dữ liệu khác nhau → phần "ghi nhớ" khác nhau → khi gộp lại sẽ **lệch**. Đây là một trong các nguyên nhân FedAvg suy giảm. |
| **SCAFFOLD** | **Biến thể cải tiến của FedAvg**. Thay vì gửi trọng số thô, nó gửi thêm **"hướng sửa"** để bù cho việc client bị trôi. Ở α = 0,1: macro-F1 **0,9008 ± 0,0157** (TB 3 seed) so với FedAvg **0,8829 ± 0,0034**; chênh này **không qua cổng thắng ghi trước** (mục 1.14), nên SCAFFOLD chỉ là mô hình **chọn để triển khai** theo tập kiểm định, **chưa chứng minh thắng FedAvg**. Mô hình đang chạy trên web: **SCAFFOLD α = 0,1, seed 42, vòng 40, macro-F1 0,9013**. |
| **FedProx** | Thêm vào mục tiêu học của mỗi client một "dây kéo" giữ nó không đi quá xa mô hình chung. Kết quả: gần như trùng FedAvg, không qua cổng. |
| **FedBN** | Mỗi client **giữ riêng lớp BatchNorm**, chỉ gộp phần còn lại. Mô hình máy chủ của FedBN thấp hơn FedAvg; bản cá nhân hoá tăng điểm trên nhãn của chính client nhưng làm tụt phần ngoài đồng (PlantDoc) nên không qua cổng. |
| **MOON** | Thêm số hạng "đối chiếu đặc trưng": kéo cách mô hình nhìn ảnh ở client lại gần mô hình chung. Không qua cổng. |
| **SCAFFOLD-BN** | **Cải tiến của nhóm**: SCAFFOLD + giữ BatchNorm riêng ở từng client. Chạy 3 seed, **0/4** theo luật ghi trước riêng. |

## 1.14. "0/8" — đọc đúng (đây là điểm cộng lớn nhất của đồ án)

> **Đây KHÔNG phải điểm thi.** Đây là **cổng thắng (gate) do đồ án TỰ ĐẶT TRƯỚC** khi có kết quả: 8 phép so thuật toán (4 thuật toán FedProx, FedBN, SCAFFOLD, MOON × 2 mức α = 0,1 và 0,5, trên 5 hạt giống 42–46), với ngưỡng ghi trước: **p_Holm ≤ 0,05**, **macro-F1 cao hơn FedAvg ≥ 0,02 (tức 2 điểm phần trăm)**, và **độ chính xác phần PlantDoc không giảm quá 0,02**. Trên web: chương 3, mục 3.3.

Kết quả: **0/8 phép so đạt**; **SCAFFOLD-BN 0/4**.

> **Ý nghĩa:** Đồ án chứng minh được **"trong bối cảnh non-IID của bài toán này, dùng FedAvg thuần là lựa chọn hợp lý; các biến thể cải tiến chưa mang lại lợi ích rõ ràng"**. Đây là **kết quả khoa học**, không phải thất bại.

**Chi tiết đáng nhớ:** SCAFFOLD ở α = 0,5 **có ý nghĩa thống kê** sau Holm (p = 0,044, 5/5 seed dương) nhưng hiệu ứng chỉ **0,97 điểm** < ngưỡng 2 điểm → không qua cổng.

**Câu nói:**
> "Em cố tình đặt trước bộ tiêu chí thắng và **báo cáo cả khi thua**. Kết quả là không có biến thể nào vượt cổng. Đây là kết quả có giá trị: nó cho biết **FedAvg thuần là đủ**, và nó ngăn đồ án rơi vào bẫy 'cứ tinh chỉnh cho tốt rồi báo cáo'."

## 1.15. Từ kỹ thuật khác — chỉ cần hiểu 1 dòng

| Từ | Hiểu 1 dòng |
|---|---|
| **Khoảng tin cậy 95%** | "Điểm này chắc chắn nằm trong khoảng 0,88–0,90". 95% là quy ước quốc tế, không phải con số ma thuật. |
| **McNemar** | Kiểm tra xem khác biệt giữa 2 mô hình có **thật sự đáng kể** hay chỉ ngẫu nhiên. |
| **ECE** | Mô hình có **tự tin thái quá** không (nói 95% chắc thì có đúng 95% không). |
| **Holm** | Cách sửa sai số khi so nhiều cặp so sánh cùng lúc (để không "tình cờ" ra kết quả đẹp). |
| **AdamW / SGD** | 2 cách "chỉnh con số bên trong" khi học. AdamW mạnh hơn SGD ở đây. |
| **Seed 42** | "Số may mắn" cố định để mọi lần chạy cho kết quả giống nhau → ai cũng tái lập được. |
| **ONNX / int8** | Xuất mô hình sang định dạng nhẹ để chạy được trên điện thoại. |
| **gRPC** | Cách "gọi" giữa các tiến trình qua mạng (mô phỏng mạng thật trên 1 máy). |
| **Fail-closed** | Thiếu bằng chứng thì **không hiện số**, thay vì hiện số cho có. |

---

# MỤC 2 — SỐ LIỆU: ĐỌC MỘT LẦN LÀ HIỂU CẢ ĐỒ ÁN

## 2.1. Dữ liệu (bản phát hành `pv_pd_v3`)

| Hạng mục | Số |
|---|---|
| Tổng bản phát hành | **57.091** ảnh = 54.244 PlantVillage + 2.847 PlantDoc |
| Vùng cách ly (loại khỏi huấn luyện) | 61 ảnh PV + 6.059 ảnh PD |
| **Tập học** (chia cho 5 client) | **37.238** ảnh (35.123 PV + 2.115 PD) |
| **Tập kiểm định** (mọi so sánh, mọi lựa chọn) | **4.613** ảnh (4.344 PV + 269 PD) |
| **Tập hiệu chỉnh** (chỉ dùng hiệu chỉnh xác suất) | **4.225** ảnh |
| **Tập legacy** (chỉ dùng kiểm thử cuối) | **11.015** ảnh (10.843 PV + 172 PD) |
| Tập ngoài hiện trường | **843** ảnh → EXT-SEL 403 (chọn mô hình) + **EXT-FINAL 440** (niêm phong, mở 1 lần) |
| Số nhóm | **38** |
| Số client | **5** |
| Chia (α = 0,1, seed 42) | 5.434 / 7.858 / 5.376 / 8.495 / 10.075 ảnh → **23 / 24 / 20 / 27 / 24 nhóm** |
| Nhóm có ≥ 90% ảnh ở một client | **18 / 38** |

## 2.2. Bảng số chính — tập kiểm định 4.613 ảnh

| Cách học | Top-1 toàn tập | Macro-F1 | Top-1 chỉ PlantVillage | Top-1 chỉ PlantDoc (269) |
|---|---|---|---|---|
| **Centralized AdamW** (gom hết ảnh) | **96,86%** | **0,9629** | 99,49% | 54,28% |
| Centralized SGD | 96,29% | 0,9549 | 99,13% | 50,56% |
| **FedAvg** (học liên kết) | **91,16%** | **0,8832** | 93,85% | 47,58% |
| **SCAFFOLD** (đang chạy trên web) | 92,07% | **0,9013** | 94,61% | 50,93% |
| Local-only client 00 | 44,11% | 0,2739 | 45,26% | 25,65% |
| Local-only client 01 | 49,77% | 0,3485 | 51,40% | 23,42% |
| Local-only client 02 | 53,52% | 0,3423 | 55,11% | 27,88% |
| Local-only client 03 | 55,84% | 0,3668 | 57,69% | 26,02% |
| Local-only client 04 | 53,31% | 0,3670 | 55,30% | 21,19% |

*(Các bản int8 cho kết quả gần như y hệt: Centralized int8 96,90% / 0,9635; FedAvg int8 91,13% / 0,8833; SCAFFOLD int8 92,20% / 0,9035.)*

**Đọc thành 3 câu:**
1. **Gom hết ảnh** → 96,86%. Đây là **mức trần**, không ai làm tốt hơn trong cùng điều kiện. Nó là cái **thước đo**.
2. **Học liên kết** → 91,16%. Đánh đổi **5,7 điểm**, đổi lại **ảnh không bao giờ rời chỗ**.
3. **Tự học riêng** → khoảng 50%. Không giao tiếp → mỗi nơi chỉ biết 20–27/38 bệnh.

## 2.3. "Đánh đổi 5,7 điểm" — nói thế nào

> "FedAvg đạt 91,16%; gom hết ảnh đạt 96,86%. Chênh **5,7 điểm phần trăm**. Đánh đổi này có giá trị không? Có — giá trị là **ảnh của trang trại không bao giờ rời trang trại**. Trong bài toán nông nghiệp thật, giá trị đó lớn hơn 5,7 điểm rất nhiều."

## 2.4. "Học chung thắng học riêng ~35 điểm"

> "Học chung 91,16%, học riêng tốt nhất 55,84%. Chênh **~35 điểm**. Và quan trọng: **càng lệch dữ liệu thì học chung càng thắng rõ** — từ +3,71 điểm (α = 100) lên tới **+54,54 điểm** (α = 0,1). Điều này chứng minh học liên kết **đặc biệt hữu ích đúng trong bối cảnh dữ liệu lệch** — tức đúng bối cảnh nông nghiệp thật."

## 2.5. "Càng lệch thì FedAvg càng kém"

| Mức lệch | α | Mỗi client có/38 nhóm | Khoảng cách tới trần AdamW |
|---|---|---|---|
| Đồng đều | 100 | 38/38 (cả 5) | ~2,02 điểm % |
| Đồng đều | 10 | 38/38 | ~2,79 điểm % |
| Vừa | 1 | — | trong khoảng trên |
| Nặng | 0,5 | — | ~2,79 điểm % |
| **Rất nặng** | **0,1** | **23/24/20/27/24** | **~7,93 điểm %** |

> "Đồ án quét 5 mức độ lệch. Khi dữ liệu còn đồng đều, học phân tán gần như bằng gom hết ảnh — chỉ kém 2–2,8 điểm. Khi dữ liệu lệch nặng, khoảng cách nhảy lên gần 8 điểm. Nói cách khác: **học liên kết chịu được lệch ở mức vừa, nhưng vỡ khi lệch quá nặng** — và đây là lý do đồ án còn thử SCAFFOLD để cải thiện."

## 2.6. "Vì sao lệch thì suy giảm?" (Q3) — 3 nguyên nhân

| Nguyên nhân | Giải thích đời thường |
|---|---|
| **Cập nhật chỉ theo hướng riêng** | Mỗi nơi học về một hướng khác nhau. Trung bình cộng của 5 hướng khác nhau = **loãng**. Độ tương đồng giữa hướng học của client và hướng học chung rơi từ **0,909** (α = 100) xuống **0,615** (α = 0,1). |
| **Lệch thống kê BatchNorm** | Mỗi nơi đo đặc trưng theo dữ liệu riêng → các con số đo không cùng thước đo → gộp lại bị lệch. |
| **Thiếu lớp bệnh tại client** | Nơi không có ảnh bệnh X thì không học được X, đồng thời có thể "lấn" sang nhóm khác. |

## 2.7. Ba dạng lệch dữ liệu — đồ án tách ra 3 loại, không chỉ 1

| Dạng lệch | Mô tả | Mức ảnh hưởng FedAvg |
|---|---|---|
| **Lệch nhãn** (số nhóm mỗi nơi khác nhau) | Nơi này có bệnh A, nơi kia không | **Gây hại chính** |
| **Lệch số lượng** (một nơi nhiều ảnh) | Cân bằng giữa client lệch | Gần như **không** làm suy giảm thêm |
| **Lệch nguồn ảnh** (trong phòng vs ngoài đồng) | Chất lượng/nền ảnh khác nhau | Gần như **không** làm suy giảm thêm |

**Câu nói (điểm hay):**
> "Đồ án không chỉ nói 'dữ liệu lệch thì tệ'. Nó **tách ra 3 dạng lệch** và đo riêng từng dạng. Kết quả: **chỉ lệch nhãn mới làm hại FedAvg** (độ lệch JS ≤ 0,00023), còn lệch số lượng và lệch nguồn ảnh gần như vô hại. Đây là phát hiện có giá trị thực tế: muốn cải thiện học liên kết thì phải tập trung vào **phân bổ nhãn**, không phải cân bằng số ảnh."

## 2.8. "Ngoài đồng" — con số đáng buồn nhưng đáng khen nhất

| Tập ảnh | Số ảnh | Centralized | FedAvg | Học riêng |
|---|---|---|---|---|
| PlantVillage (phòng thí nghiệm) | 4.344 | 99,49% | 93,85% | 45,3% – 57,7% |
| PlantDoc (ngoài đồng) | 269 | 54,28% | 47,58% | 21,2% – 27,9% |
| EXT-FINAL (hiện trường) | 440 | — | — | **mọi nhóm chỉ 10–17%** |

**Câu nói:**
> "Đây là hạn chế lớn nhất của đồ án và em nói thẳng: mô hình học trên ảnh phòng thí nghiệm thì ra đồng thật thì điểm tụt mạnh, kể cả xuống 10–17% ở bộ hiện trường. Nguyên nhân là mô hình học nền sạch, không quen nhiễu ngoài đồng. Hướng phát triển đầu tiên của đồ án là **bổ sung ảnh ngoài đồng**."

## 2.9. Chi phí truyền thông & nén (nếu bị hỏi)

| | Gom về một chỗ | Ở nguyên từng máy |
|---|---|---|
| Gửi qua mạng | Ảnh, ~1.524 MB một lần | Trọng số, ~2.510 MB (40 vòng, 2 chiều) |
| Tương đương | | **3,1×** |
| SCAFFOLD | | 5.001 MB (nhỏ hơn nhiều) |
| int8 | | 6,24 → 4,36 MB (−30%) |

**Nói:** "Phân tán **không tiết kiệm băng thông** trong cấu hình này. Lợi ích là **dữ liệu không rời client**."

## 2.10. Số liệu kỹ thuật đã kiểm chứng

| Hạng mục | Kết quả |
|---|---|
| SHA-256 hai chiều trên Flower | **2.400 lượt / 6 run → tất cả đạt** |
| Sai lệch gộp lớn nhất mỗi run | **2,98e-08 đến 2,38e-07** |
| Pre-flight hash | 30 lượt, đạt |
| Chấm lại tập kiểm định trên CPU | **14/14 phép so khớp tuyệt đối** |
| Kiểm tra trùng ảnh bản phát hành | **0 phần tử trùng**; mọi cách chia client là tập con của tập học |
| Flower 40 vòng khớp từng bit | **3/3 hạt giống** |
| Kiểm thử tự động | core 32 pass · scientific guard 18 pass · network 17 pass · tổng **856 pass, 1 fail** (fail là test timing, không liên quan kết quả) |

## 2.11. ⚠️ PHÂN BIỆT HAI BỘ SỐ TRÊN WEB (rất hay bị hỏi)

| | **Mục 4.1 – 4.6** | **Mục 4.7** |
|---|---|---|
| Tập | Kiểm định **4.613 ảnh** của đề tài | Quét riêng trên bộ thử **13.101 ảnh** |
| Hạt giống | 42 (web phục vụ) | Trung bình 3 hạt giống |
| Số tiêu biểu | Tập trung **96,86%**; FedAvg **91,16%** | Tập trung **97,69%**; phân tán **96,97% → 93,93%**; tự học **46,55%** |
| Vai trò | **Số trình bày ở chương 5** | Số độ nhạy theo mức lệch, giữ lại |

**Câu chốt dùng chung:**
> "Cả hai đúng nhưng khác tập đo. Số em trình bày ở chương 5 là số trên tập kiểm định 4.613 ảnh; mục 4.7 là một lần quét tham số riêng trên 13.101 ảnh, em giữ để so sánh độ nhạy theo mức lệch, **không so trực tiếp với nhau**."

**Ngoài ra:** còn có "Đợt 1/2/3" — đó là các **mốc nghiệm thu của khoa**, KHÔNG phải tên bộ dữ liệu. Đừng dùng để gọi bộ quét 4.7.

## 2.12. Tóm tắt 10 giây để nhớ

| Nhớ | Số |
|---|---|
| Gom hết ảnh (không làm được thật) | **96,86%** |
| Học liên kết FedAvg (ảnh ở lại) | **91,16%** |
| SCAFFOLD (đang chạy trên web) | macro-F1 **0,9013** |
| Học riêng, không giao tiếp | **~50%** (macro-F1 0,27–0,37) |
| Ngoài đồng (PlantDoc) | **47,58%** (FedAvg) — hạn chế lớn nhất |
| Lợi ích học chung vs học riêng | **+35 điểm**, tới **+54,5 điểm** khi lệch nặng |
| Cổng thắng tự đặt | **0/8** (kết quả khoa học, không phải lỗi) |
| Truyền thông | ảnh 1.524 MB một lần vs trọng số 2.510 MB / 40 vòng (**3,1×**) |

---

# MỤC 3 — WEB: TỪNG MỤC, TỪNG NÚT, NHÌN VÀO ĐÂU

> Web có **8 mục** trên thanh trên cùng + **Phụ lục kỹ thuật** ở chân trang.
> Màu theo trụ cột: **xanh dương = Tập trung · xanh lá = Học phân tán · cam = Học riêng**.
> Nút **Nền tối / Nền sáng** ở góc trên bên phải. Khi in luôn dùng nền sáng.

## 3.0. Bản đồ (in ra dán cạnh bàn)

| Mục | Đường dẫn | Dùng để làm gì |
|---|---|---|
| **1. Giới thiệu** | `#gioi-thieu` | Mở lời: bài toán + 3 câu hỏi nghiên cứu + dải 3 số kết quả chính |
| **2. Dữ liệu** | `#du-lieu` | Mục 2.3: **bảng 38 nhóm × 5 client** — bằng chứng cứng cho Q2 |
| **3. Phương pháp** | `#phuong-phap` | Ba thẻ trụ cột (3 cách học) + 4 bước FedAvg + công thức gộp |
| **4. Kết quả** | `#ket-qua` | 7 tab con (xem 3.4) |
| **5. Kết luận** | `#ket-luan` | Mục 5.1: **3 thẻ trả lời 3 câu hỏi nghiên cứu** |
| **Demo · Chẩn đoán ảnh** | `#chan-doan` | **Cảnh quan trọng nhất**: 1 ảnh, 3 cách trả lời cùng lúc |
| **Demo · Cộng đồng tham gia** | `#hoc-lien-ket` | Cơ chế FL chạy thật trong trình duyệt: ảnh ở lại máy |
| **Demo · Đo qua mạng** | `#flower` | Flower chạy thật + mã băm SHA-256 khớp từng bit |
| **Phụ lục kỹ thuật** | `#phu-luc` | A đối chiếu số · B mã băm · C hạng mục KT · D chạy thử · E trọng số |

## 3.1. Trang "1. Giới thiệu" (`#gioi-thieu`)

**Thấy gì:**
- Khung đầu: **đề tài** đầy đủ.
- Sơ đồ **FedAvg chuyển động một lượt** mỗi lần vào trang (máy chủ → 5 client → gộp lại). Nút **"Xem lại"** để xem lại. Tự tắt nếu hệ điều hành bật "giảm chuyển động".
- Mục **1.2**: **3 câu hỏi nghiên cứu**.
- Dải **3 số kết quả chính** ngay dưới.
- Mục **1.3**: kết quả chính đầy đủ.

**Trình bày (30 giây):**
> "Đây là đề tài của em: nhận diện bệnh trên cây trồng bằng học liên kết — dữ liệu ảnh không bao giờ rời khỏi nơi nó được tạo ra. Em xin trả lời 3 câu hỏi nghiên cứu. Sơ đồ này là cách 5 cơ sở học chung mà không trao đổi ảnh."

## 3.2. Trang "2. Dữ liệu" (`#du-lieu`) — **QUAN TRỌNG NHẤT cho Q2**

**Cấu trúc:**
- **Mục 2.1–2.2**: hai nguồn ảnh + ba tập dữ liệu (xem bảng ở Mục 2.1).
- **Thẻ "18/38 nhóm có từ 90% ảnh trở lên nằm ở một client"** (mục 2.2).
- **Mục 2.3 "Dữ liệu của từng client"**:
  - 5 thẻ client: số ảnh **5.434 / 7.858 / 5.376 / 8.495 / 10.075**; số nhóm **23 / 24 / 20 / 27 / 24**.
  - Nút gập **"Xem bảng đầy đủ 38 nhóm × 5 client"** → bảng nhiệt 38 hàng × 5 cột.
  - Nút chuyển **"Số ảnh để học" ⇄ "Tỉ lệ nhận đúng"**.

**Trình bày (45 giây) — cảnh thuyết phục nhất:**
> "Đây là bằng chứng có hệ thống. Bảng này có 38 bệnh (hàng) × 5 client (cột). Mỗi ô là số ảnh của client đó có về bệnh đó. Tôi đổi sang chế độ **'Tỉ lệ nhận đúng'** — cùng bảng đó nhưng giờ là tỉ lệ mô hình học riêng của client đó đoán đúng. Ở những ô **không có ảnh**, tỉ lệ **luôn bằng 0%**. Không phải mô hình học kém — là **không có dữ liệu để học**. Và thẻ phía trên cho thấy 18 trong 38 bệnh có từ 90% ảnh trở lên nằm ở đúng một client."

**Nếu bị hỏi "sao có ảnh trùng?"** → **Phụ lục A → "Kiểm tra trùng ảnh"**: bản phát hành có **0 phần tử trùng**, mọi cách chia client đều là tập con của tập học.

## 3.3. Trang "3. Phương pháp" (`#phuong-phap`)

**Thấy gì:**
- **Ba thẻ trụ cột**: Centralized (xanh dương) / FedAvg (xanh lá) / Local-only (cam).
- **Thuật toán FedAvg: 4 bước** + **công thức gộp** \(w = \sum_k \frac{n_k}{n} w_k\).
- **Mục 3.3 Thuật toán chịu dữ liệu lệch và luật cổng thắng**: FedProx, SCAFFOLD, FedBN, MOON, SCAFFOLD-BN (mỗi cái một dòng); luật cổng thắng ghi trước (3 điều kiện: p_Holm ≤ 0,05; macro-F1 hơn FedAvg ≥ 0,02; PlantDoc không giảm quá 0,02); kết quả **0/8** và **SCAFFOLD-BN 0/4**.
- Mục 3.4 Thiết lập thí nghiệm: MobileNetV3-Small, 38 nhóm, ImageNet, 5 client, α = 0,1, seed 42, 40 vòng.
- Mục 3.5 Cách đánh giá: Top-1, Macro-F1, khoảng tin cậy, McNemar, hạt giống, kiểm định t ghép cặp + Holm, ECE.

**Trình bày (30 giây):**
> "Ba cột này là ba cách tổ chức học. Cột phân tán là cột em nghiên cứu. Công thức gộp là thứ duy nhất khác biệt: mỗi client trả về trọng số của mình, máy chủ lấy **trung bình có trọng số theo số ảnh** — ai nhiều ảnh hơn thì đóng góp nhiều hơn. Nếu chia đều 5 client thì mỗi cái 20%."

## 3.4. Trang "4. Kết quả" (`#ket-qua`) — 7 tab con

| Tab con | Nội dung | Dùng khi nào |
|---|---|---|
| **Tổng hợp** | 3 số lớn + biểu đồ + **bảng mô hình** (2 Centralized, FedAvg, SCAFFOLD, 5 Local-only, các bản int8) + lịch sử Centralized | **Cảnh C** — nơi có đầy đủ số để đọc |
| **Tập giữ riêng và thống kê** | Bảng kiểm thử cuối P6 **của nhóm huấn luyện** (PD-172, PD-463, PlantVillage legacy, EXT-FINAL; TB ± SD giữa các hạt giống) + 4 phép so Holm; đồ án **không tự chạy lại** trên các tập này (quy tắc test mở một lần) | "Số này có đẹp hơn thật không" |
| **Phân tích lỗi** | Nhóm bệnh PlantDoc, ma trận nhầm lẫn, dự đoán sai tự tin | "Sai ở đâu" |
| **Độ tin cậy xác suất** | ECE, hiệu chỉnh nhiệt độ | "Nói 95% chắc thật không" |
| **Ba cách nhận diện** | So 3 cách trên cùng tập, có chỉ số McNemar | "Khác biệt có thật không" |
| **Nén và lượng tử hóa** | Nén trọng số khi truyền, ONNX int8, đo độ trễ | "Truyền qua mạng tốn bao nhiêu" |
| **Phân tán và tập trung** | **Quét 5 mức α** + chứng minh truyền bit-chính-xác | **Cảnh D** — câu trả lời Q1 |

**Cách trình bày ở tab "Tổng hợp" (Cảnh C):**
> "Trên 4.613 ảnh kiểm định: **tập trung 96,86%** macro-F1 0,9629; **FedAvg 91,16%** macro-F1 0,8832; **SCAFFOLD macro-F1 0,9013**; **học riêng chỉ 0,27–0,37**. Học phân tán đánh đổi **5,7 điểm** so với gom hết ảnh, và thu được **~35 điểm** so với tự học riêng."

**Nút chuyển nguồn ảnh "PlantVillage ⇄ PlantDoc"** trong tab Tổng hợp: đây là cách thể hiện Q3 mạnh nhất trên trang kết quả — bấm sang PlantDoc thì mọi cột số tụt mạnh.

## 3.5. Trang "5. Kết luận" (`#ket-luan`)

**Mục 5.1 — 3 thẻ trả lời 3 câu hỏi nghiên cứu** (phải thuộc):

| Thẻ | Tiêu đề | Nội dung |
|---|---|---|
| **Thẻ 1** | So với gom ảnh (Centralized) | FedAvg **−5,7 điểm** toàn tập; nhưng ở α = 100 → 0,5 chỉ kém **2,02 – 2,79 điểm**, chỉ kém rõ ở α = 0,1 (**7,93 điểm**) |
| **Thẻ 2** | So với học riêng (Local-only) | Lợi ích tăng dần theo độ lệch: **+3,71 điểm** (α = 100) → **+54,54 điểm** (α = 0,1) |
| **Thẻ 3** | Từ ảnh trong phòng sang ngoài đồng | **Không giữ được.** PlantDoc: FedAvg 47,58% so với 91,16% → **−43 điểm**. EXT-FINAL (440 ảnh): mọi nhóm **10–17%** |

**Mục 5.2** — hạn chế (có mục "Bảo vệ riêng tư mạnh hơn").
**Mục 5.3** — hướng phát triển + mục **"Thuật toán chịu non-IID"** (nhắc lại 0/8). Luật cổng thắng giải thích đầy đủ ở **chương 3, mục 3.3**.

**Trình bày (30 giây):**
> "Ba thẻ này là câu trả lời cho 3 câu hỏi nghiên cứu. Thẻ 1: học phân tán đánh đổi 5,7 điểm so với gom hết ảnh, nhưng khi dữ liệu còn đồng đều thì chỉ kém 2–2,8 điểm. Thẻ 2: học chung thắng học riêng, và càng lệch dữ liệu càng thắng rõ — tới 54,5 điểm. Thẻ 3: khi ra ngoài đồng thì độ chính xác không giữ được, và em nói thẳng đây là hạn chế lớn nhất."

## 3.6. Demo "Chẩn đoán ảnh" (`#chan-doan`) — **CẢNH QUAN TRỌNG NHẤT**

### Bước 1: Chọn ảnh
- Lưới ảnh mẫu có sẵn **19 ảnh** (12 PlantVillage + 7 PlantDoc), tên file đánh số `01-…` đến `19-…`.
- **Các nút lọc (chip)**: `Tất cả` / `Nhận đúng cao` / `Nhận đúng trung bình` / `Nhận đúng thấp` / `PlantVillage` / `PlantDoc`.
  - Lọc theo **mức độ khó của ảnh** (tính từ kết quả đã biết), không phải do người chấm.
- Nút **"Xem tất cả ảnh"** mở rộng lưới.
- **Ảnh nên chọn**: **`13-Potato_Early_blight-PD.jpg`** (Potato — Early blight, ảnh ngoài đồng) — vì **Local-only sai, FedAvg/Centralized đúng** → đúng đường kết luận đồ án.

### Bước 2: Chọn nhãn thật (bắt buộc — nếu bỏ thì không có dấu ✓/✕)
- Ô **"Nhãn thật (nếu biết, để chấm đúng/sai)"** → chọn `Potato — Early blight`.
- Ô **"Loại cây (nếu biết)"** → chọn loại cây, để web tính chỉ số **"đúng loại cây"** (đúng cây, kể cả sai bệnh).
- Không chọn nhãn → web hiện "chưa biết nhãn thật" và **không chấm**.

### Bước 3: Bấm nút
- Nút lớn **"Chẩn đoán bằng cả 3 cách"** → chạy **3 mô hình song song**, đợi **10–20 giây**.
- Nút nhỏ **"Tổng hợp các mô hình"** → mở hộp thoại bảng **7 mô hình** (Centralized / FedAvg / SCAFFOLD / 5 Local-only) trên cùng ảnh.
- Nút **"In kết quả"** → in ra giấy.

### Bước 4: Đọc kết quả (3 tab)

| Tab | Dùng để nói gì |
|---|---|
| **Local only** | Dòng tiêu đề **"x/5 client nhận đúng nhóm thật"** + khối *"Vì sao các client khác nhau"* — web **tự nêu client nào có 0 ảnh** của nhóm này. **Đây là mảnh ghép quan trọng nhất.** |
| **PlantVillage** | Mô hình tham chiếu (mô hình ngoài, đã được chấm lại trên chính tập kiểm định của đồ án). |
| **Cộng đồng** | Phiên bản cộng đồng mới nhất. |

### Bước 5: Grad-CAM (tuỳ chọn)
- Nút xoay **"Ảnh gốc" ⇄ "Vùng mô hình nhìn"** → lớp phủ màu đỏ-vàng-xanh.
- **Phải nói:** "Grad-CAM là **gợi ý trực quan**, giúp xem máy đang nhìn vào đốm bệnh hay nền/cành. Nó là **chỉ dấu trực quan**, không phải bằng chứng nhân quả."

### Lời dẫn Cảnh A (viết sẵn, đọc khi quay)
> "Đây là một ảnh ngoài đồng, nhóm Potato — Early blight. Ở thẻ Local only, em chọn luôn nhãn thật để web chấm giúp. Kết quả: chỉ **2/5 client** đoán đúng. Lý do web tự nêu ngay dưới đây — những client còn lại **không có ảnh nào** của nhóm bệnh này trong dữ liệu của họ, nên về nguyên tắc họ không thể nhận ra. Bấm 'Tổng hợp các mô hình' để thấy cùng ảnh này đi qua Centralized, FedAvg, SCAFFOLD và cả 5 mô hình cục bộ."

## 3.7. Demo "Cộng đồng tham gia" (`#hoc-lien-ket`)

**3 thẻ ý đầu trang** (chỉ vào, đọc nhanh):
1. "**Ảnh ở lại máy bạn**"
2. "**Chỉ gửi trọng số lớp cuối** (38.950 tham số, ~156 KB)"
3. "**Máy chủ gộp khi đủ người**"

**Khung "Tham gia bằng mã" — 4 bước:**
1. Nhập mã (do người tổ chức phát) → bấm **"Tham gia"**
2. Gán nhóm bệnh cho từng ảnh (nút **"Gán cho ảnh chưa có nhóm"** và **"Xóa hết ảnh"**)
3. Bấm **"Huấn luyện trên máy này"** — trình duyệt tự học lớp cuối
4. Bấm **"Gửi trọng số lên máy chủ"** — chỉ gửi ~156 KB
5. Nút **"Rời phiên"** để thoát

**Lưu ý:** tính năng này **cần mã tham gia do người quản trị phát** và **chỉ chạy khi máy chủ có sẵn artifact**. Trong phần trình bày chỉ nói về **cơ chế**, không cần chạy thật.

**Lời dẫn Cảnh F:**
> "Ở trang cộng đồng, ảnh không bao giờ rời máy người dùng; trình duyệt tự học lớp cuối và chỉ gửi 38.950 tham số, tức khoảng 156 KB. Em trình bày cơ chế này; phần chạy thật cần mã tham gia do người tổ chức phát nên em không chạy trong video."

## 3.8. Demo "Đo qua mạng" (`#flower`) — bằng chứng mạnh nhất về kỹ thuật

- Mục gập **"Phiên thử có sẵn trên máy chủ web"** → nút **"Chạy kiểm chứng ngay (khoảng 30 giây)"**.
  - Nếu web yêu cầu quyền quản trị → đăng nhập ở `/quan-tri` rồi quay lại. **Không muốn đăng nhập thì bỏ qua**, dùng bằng chứng đã lưu.
- Mục gập **"Phiên đã lưu"** (bằng chứng có sẵn, không cần đăng nhập):
  - **Bảng "Chuỗi mã băm khớp đến checkpoint"** → mã băm đầu vào vòng r+1 = mã băm sau gộp vòng r.
  - Ô **"Trọng số gửi đúng từng bit"** → số lượt so sánh đạt / không đạt.
  - Ô **"Thử cố tình sai" → "Bị loại"** → mô phỏng client gửi trọng số sai; máy chủ phát hiện qua mã băm và loại bỏ.
  - Bảng **từng vòng**: số client, điểm, thời gian, mã băm.

**Lời dẫn Cảnh G:**
> "Ở trang đo qua mạng, em chạy một phiên Flower ngay bây giờ. Máy chủ **tự tính lại mã băm** trọng số vừa nhận và so với mã băm client khai; các lượt so đều khớp, tức trọng số đến máy chủ không sai một bit. Khi em mô phỏng một client cố tình gửi sai, máy chủ phát hiện qua mã băm và **loại bỏ** cập nhật đó."

**Phải nói trước khi bấm "Chạy kiểm chứng":**
> "Phiên này **không đo độ chính xác** — máy chủ demo không có ảnh nên client học trên ảnh nhiễu. Nó chỉ chứng minh **điều phối và phép gộp chạy đúng**."

## 3.9. Phụ lục kỹ thuật (`#phu-luc`) — vào từ **chân trang**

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

**Lời dẫn Cảnh H:**
> "Đây là bấm nút huấn luyện thật trên máy chủ: 6 tiến trình Python trao đổi trọng số qua gRPC ngay trên máy chủ. Em xin nói rõ trước: mô hình học trên ảnh nhiễu nên độ chính xác ở mức đoán ngẫu nhiên 1/38 là **đúng kỳ vọng** — phần được chứng minh là **tính toán và điều phối**, không phải độ chính xác."

---

# MỤC 4 — KỊCH BẢN QUAY VIDEO (5 PHÚT, 8 CẢNH)

**Chuẩn bị trước:** mở sẵn 4 tab `#chan-doan`, `#ket-qua`, `#du-lieu`, `#flower`. Tắt thông báo trình duyệt. Chừa 20 giây đệm đầu/cuối.

| Cảnh | Nội dung | Trang | Thời lượng |
|---|---|---|---|
| **A** | "Ba cách học, một ảnh" — chọn ảnh 13, chọn nhãn thật, bấm "Chẩn đoán bằng cả 3 cách", đọc thẻ Local only, mở "Tổng hợp các mô hình" | `#chan-doan` | 0:00 → 1:00 |
| **B** | "Vì sao Local-only sai" — bảng 38 nhóm × 5 client, đổi sang "Tỉ lệ nhận đúng", chỉ ô 0%, quay lại thẻ "18/38" | `#du-lieu` | 1:00 → 1:30 |
| **C** | "Số liệu chính thức" — bảng tab Tổng hợp, đọc các dòng số | `#ket-qua` | 1:30 → 2:10 |
| **D** | "Mức đánh đổi theo độ lệch" — biểu đồ quét 5 mức α (tab "Phân tán và tập trung") | `#ket-qua` | 2:10 → 2:40 |
| **E** | "Giới hạn khi ra ngoài đồng" — đổi nguồn ảnh sang PlantDoc + thẻ thứ 3 ở chương 5 | `#ket-qua` + `#ket-luan` | 2:40 → 3:05 |
| **F** | "Cơ chế: ảnh không rời máy" — 3 thẻ ý đầu trang + khung "Tham gia bằng mã" | `#hoc-lien-ket` | 3:05 → 3:30 |
| **G** | "Flower chạy thật và mã băm khớp" — bảng mã băm, ô "Trọng số gửi đúng từng bit", ô "Thử cố tình sai" | `#flower` | 3:30 → 4:20 |
| **H** | "Bấm nút huấn luyện thật" — bấm "FedAvg qua Flower · 5 client" → "Bắt đầu" → quan sát tiến trình → "Dừng tiến trình" | `#phu-luc` | 4:20 → 4:50 |

**Lời dẫn đầy đủ:** xem Mục 3.6 (Cảnh A), 3.2 (Cảnh B), 3.4 (Cảnh C), 3.4 (Cảnh D), 3.5 (Cảnh E), 3.7 (Cảnh F), 3.8 (Cảnh G), 3.9 (Cảnh H).

## 4.1. Câu chốt cuối video (nói thẳng, KHÔNG nói trước)
> "Các con số em vừa trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định. Phần demo này chỉ chứng minh **hệ thống chạy đúng**: điều phối, phép gộp, và việc trọng số truyền qua mạng không sai một bit."

## 4.2. Checklist kỹ thuật quay

- [ ] Độ phân giải 1920×1080, tỉ lệ 100%, trình duyệt **không** toàn màn hình (để giữ thanh điều hướng trong khung hình)
- [ ] Zoom trình duyệt 100%, ẩn thanh đánh dấu (Ctrl+Shift+B), ẩn cảnh báo quyền
- [ ] Tắt thông báo trình duyệt, tắt trình chiếu slide, tạm tắt phần mềm quét virus nếu làm chậm
- [ ] Mạng dây/mifi ổn định; **không** dùng VPN/WARP
- [ ] Kiểm trước: `/api/evidence/summary` còn `available: true`; tab "Tổng hợp" vẽ được biểu đồ; bảng 38×5 mở được
- [ ] Chọn sẵn ảnh `13-Potato_Early_blight-PD.jpg`; **không** upload ảnh từ máy lúc quay
- [ ] Thử "Chẩn đoán bằng cả 3 cách" **1 lần trước** để biết chờ bao lâu
- [ ] Quay **một lần liền** 5 phút; nếu vấp thì dừng 3 giây rồi quay lại từ đầu cảnh đó

## 4.3. Phương án dự phòng

1. **Web chậm/sập** → chuyển sang bảng số liệu tĩnh ở `#ket-qua` tab "Tổng hợp"; nói "bảng này là số em báo cáo ở chương 4".
2. **Không đăng nhập quản trị được** → bỏ Cảnh G và Cảnh H, dùng bằng chứng đã lưu ở mục "Chuỗi mã băm khớp đến checkpoint" và biểu đồ ở tab "Phân tán và tập trung".
3. **Cần dự phòng cứng** → quay sẵn 1 video 6–8 phút có đủ Cảnh A + B + C + G, dùng làm bản dự phòng khi trình bày trực tiếp.

---

# MỤC 5 — BẢNG TRA CỨU NHANH KHI BỊ HỎI

| Hội đồng hỏi | Mở | Chỉ vào ô nào |
|---|---|---|
| "Mục tiêu đồ án là gì?" | `#gioi-thieu` | Mục **1.2** (3 câu hỏi nghiên cứu) |
| "Ba cách học khác nhau chỗ nào?" | `#phuong-phap` | 3 thẻ trụ cột + **công thức gộp** |
| "Số 96,86% / 91,16% / 0,27–0,37 ở đâu?" | `#ket-qua` → Tổng hợp | Bảng mục 4.1 |
| "Chênh bao nhiêu so với tập trung?" | `#ket-luan` → 5.1 | **Thẻ 1** |
| "Học chung hơn tự học riêng không?" | `#ket-luan` → 5.1 | **Thẻ 2** |
| "Ngoài đồng thì sao?" | `#ket-luan` → 5.1 | **Thẻ 3** |
| "Vì sao Local-only kém? Chứng cứ?" | `#du-lieu` → 2.3 | Bảng 38×5 → nút **"Tỉ lệ nhận đúng"** → ô 0% |
| "Mỗi client học bao nhiêu nhóm?" | `#du-lieu` → 2.3 | Thẻ 5 client (23/24/20/27/24) |
| "Càng lệch thì sao?" | `#ket-qua` → Phân tán và tập trung | Biểu đồ quét 5 mức α |
| "0/8 phép so là gì? Cổng thắng?" | `#phuong-phap` → 3.3 (luật); `#ket-luan` → 5.3 (nhắc lại) | Mục 3.3 "Luật cổng thắng"; mục "Thuật toán chịu non-IID" |
| "Số có bị nhập tay không?" | `#phu-luc` → A | "Đối chiếu kết quả suy luận" + "Kiểm tra trùng ảnh" |
| "Dữ liệu có bị rò rỉ không?" | `#phu-luc` → B | Mã băm SHA-256 của mô hình, dữ liệu, phân hoạch |
| "Ảnh có rời máy không?" | `#hoc-lien-ket` | 3 thẻ ý đầu trang |
| "Flower có chạy thật không?" | `#flower` | "Chuỗi mã băm khớp đến checkpoint" + "Trọng số gửi đúng từng bit" |
| "Bảo mật riêng tư thế nào?" | `#ket-luan` → 5.2 | Hạn chế "Bảo vệ riêng tư mạnh hơn" |
| "Còn làm được gì nữa?" | `#phu-luc` → C | "Hạng mục kỹ thuật" |
| "Truyền qua mạng tốn bao nhiêu?" | `#ket-qua` → Nén và lượng tử hóa | Bảng truyền thông |

## 5.1. Câu hỏi khó — đã có sẵn câu trả lời

| Câu hỏi | Trả lời ngắn (nói tự nhiên) |
|---|---|
| "Số trên demo có dùng trong báo cáo không?" | "Không. Demo chạy CPU, ảnh ít, vòng ít, mô hình khởi từ ImageNet nên chỉ chứng minh hệ thống. **Số báo cáo là các run 40 vòng trên GPU, đo trên 4.613 ảnh kiểm định**." |
| "5 client có phải 5 máy thật không?" | "Không, 5 client là **5 phân vùng của cùng một bộ ảnh — mô phỏng non-IID**, không phải 5 nông hộ thật. Máy thật là phần đo 2 laptop." |
| "Demo có làm giảm số liệu không?" | "Không. Web đọc số từ registry đã kiểm SHA-256 của checkpoint và manifest; **sai một byte là ẩn số (fail-closed)**. Nhóm đã chấm lại 4.613 ảnh trên CPU: **14/14 phép so khớp tuyệt đối**." |
| "Tab 4.1 ghi 96,86%, tab 4.7 ghi 97,69% — số nào đúng?" | "**Cả hai đúng, khác tập đo.** 4.1 là tập kiểm định 4.613 ảnh (số em trình bày ở chương 5); 4.7 là quét riêng trên 13.101 ảnh. Hai bộ số không so trực tiếp." |
| "Sao điểm ngoài đồng thấp thế?" | "Vì mô hình học trên ảnh lá cắt trên nền sạch. Ra đồng thật có cành, nắng, bóng râm, sâu bọ. Đây là **hạn chế thật của dữ liệu**, không phải lỗi kỹ thuật. Hướng phát triển đầu tiên là **tăng ảnh ngoài đồng**." |
| "Có cách nào giữ riêng tư mà vẫn chính xác không?" | "Có — đó là hướng phát triển: thêm nhiễu vào trọng số (differential privacy) hoặc mã hóa cập nhật, đánh đổi thêm một ít điểm. Đồ án đã nêu trong mục hạn chế." |
| "Có nên dùng mô hình to hơn không?" | "Bài toán này ưu tiên **chạy được trên điện thoại tại hiện trường**, nên MobileNetV3-Small là lựa chọn có chủ đích. Đồ án có bảng nén và lượng tử hóa int8 để đo chi phí truyền." |
| "Vì sao FedAvg vẫn thua gom hết ảnh?" | "Vì mỗi client chỉ có 20–27/38 nhóm, các cập nhật của họ chỉ theo hướng riêng nên trung bình cộng bị loãng — độ tương đồng hướng rơi từ 0,909 xuống 0,615. Thêm lệch BatchNorm và thiếu lớp tại client." |
| "Phân tán có tiết kiệm băng thông không?" | "**Không** trong cấu hình này: ảnh 1.524 MB một lần vs trọng số 2.510 MB (40 vòng, 2 chiều) = 3,1×. Lợi ích là **dữ liệu không rời client**." |
| "Flower có tương đương bản tự cài không?" | "Trên toàn bộ ảnh chênh 0,11 điểm, nhưng ảnh ngoài đồng chênh 0,96 điểm, lớn hơn dao động giữa các lần chạy. Nên em **chưa kết luận tương đương trên mọi nhóm**." |
| "Seed là gì?" | "Số cố định phần ngẫu nhiên. Em chạy 3 seed cho bảng α và 5 seed cho bảng thuật toán để xem kết quả có do may rủi không, dấu ± là độ dao động." |
| "Client gửi những gì?" | "Trọng số, số ảnh, độ biến thiên và các mã để máy chủ đối chiếu. **Không gửi ảnh, độ chính xác, loss, thời gian.**" |
| "Còn gì chưa xong?" | "Cấu hình huấn luyện chính trên Flower với máy chủ tách riêng, đo trên thiết bị biên, và bộ sinh phân hoạch gốc trong kho mã." |

## 5.2. 5 lỗi tai thường gặp khi demo

| Lỗi | Biểu hiện | Cách tránh |
|---|---|---|
| **Quên chọn nhãn thật** | Web không hiện dấu ✓/✕ | Chọn nhãn **trước khi** bấm "Chẩn đoán bằng cả 3 cách" |
| **Đợi quá lâu** | Nghĩ web treo | Nói: "Bảy mô hình chạy song song trên CPU, em đợi khoảng 15 giây." |
| **Bấm "Chạy kiểm chứng" mà không đăng nhập** | Web báo cần quyền | Đăng nhập ở `/quan-tri` trước, hoặc bỏ qua dùng bằng chứng đã lưu |
| **Upload ảnh từ máy lúc quay** | Mất thời gian, chọn nhầm file | Dùng ảnh mẫu có sẵn (`13-Potato_Early_blight-PD.jpg`) |
| **Giải thích số demo là số báo cáo** | Hội đồng bắt lỗi | Luôn nói câu chốt ở Mục 4.1 |

---

# MỤC 6 — CHECKLIST 30 GIÂY TRƯỚC KHI LÊN

- [ ] Mở được 5 tab: `#gioi-thieu`, `#du-lieu`, `#ket-qua`, `#chan-doan`, `#flower`
- [ ] Tab "Tổng hợp" ở `#ket-qua` vẽ được biểu đồ (không trắng)
- [ ] Bảng 38 nhóm × 5 client ở `#du-lieu` mở được, nút "Tỉ lệ nhận đúng" bấm được
- [ ] Ở `#chan-doan`: bấm ảnh `13-Potato_Early_blight-PD.jpg` → chọn nhãn thật → bấm "Chẩn đoán bằng cả 3 cách" → **thử trước 1 lần để biết chờ bao lâu**
- [ ] Ở `#flower`: mục gập "Phiên đã lưu" mở được, thấy bảng mã băm
- [ ] Đăng nhập quản trị ở `/quan-tri` (nếu muốn chạy phiên kiểm chứng)
- [ ] Tắt thông báo trình duyệt, ẩn thanh đánh dấu, tắt trình chiếu slide
- [ ] Mạng ổn định, **không dùng VPN/WARP**
- [ ] Trình duyệt 100%, **không toàn màn hình**
- [ ] **Đọc lại Mục 0 và Mục 2.12** — đó là phần hội đồng hỏi nhiều nhất

---

# MỤC 7 — DANH SÁCH TÀI LIỆU LIÊN QUAN (để tra cứu sâu)

## 7.1. Nhóm "WEB & DEMO" — đọc khi cần hiểu web sâu
| File | Vai trò |
|---|---|
| `docs/WEB_DEMO_GD1_GD2.md` | **Nguồn số liệu và cấu trúc web.** Bảng mapping trang ↔ API. Trình tự demo chuẩn. |
| `docs/KICH_BAN_DEMO_WEB_2026-12-02.md` | Kịch bản 8 cảnh + lời dẫn viết sẵn (bản đầy đủ hơn Mục 4 ở đây). |
| `docs/GIAI_THICH_KY_THUAT_PHUONG_PHAP_2026-12-02.md` | **Công thức và mục đích của từng phương pháp** trên web (lý thuyết lẫn demo): FedAvg, SCAFFOLD, FedProx, FedBN, MOON, Dirichlet, chỉ số, nén, SHA-256, Grad-CAM, cộng đồng, Flower. |
| `docs/KE_HOACH_BAO_VE_2026-12-02.md` | Kế hoạch bảo vệ 15 phút, chia người nói, slide tối thiểu, **bảng đối chiếu số 3 chiều (web / luận văn / mã)**. |
| `docs/HUONG_DAN_DEMO_THU_CONG.md` | Demo thủ công 2 laptop, đo LAN, bảng "mã → mức → thấy → nói". |
| `docs/GIAI_THICH_DE_DUNG_2026-12-02.md` | Bản giải thích dễ hiểu (bản này gộp lại). |
| `docs/COMMUNITY_FL.md` | Trang "Cộng đồng tham gia" — cơ chế FL trong trình duyệt. |
| `docs/ARCHITECTURE.md` | Sơ đồ kiến trúc chuẩn hoá cho báo cáo. |
| `docs/MODEL_REGISTRY.md` | Hợp đồng "nguồn sự thật duy nhất" của registry (5 điều kiện để model được hiện). |
| `docs/THAY_MO_HINH_WEB.md` | Cách thay gói mô hình trên web bằng 1 lệnh. |
| `docs/SERVER_DEPLOY_20261005.md` | Triển khai web demo trên EC2 (máy chủ công khai). |
| `docs/AWS_DEPLOYMENT_GUIDE.md` | Hướng dẫn triển khai end-to-end (đã chuyển sang Oracle Cloud). |
| `docs/HUONG_DAN_DO_TOC_DO_LAN.md` | Đo tốc độ FedAvg giữa 2 máy trong LAN. |
| `docs/RUNBOOK.md` | Các lệnh vận hành hiện hành. |

## 7.2. Nhóm "SỐ LIỆU & KẾT QUẢ"
| File | Vai trò |
|---|---|
| `docs/CAU_HOI_BAO_VE_2026-10-19.md` | **Bộ 30+ câu hỏi hội đồng kèm gợi ý trả lời.** Tài liệu tra cứu số 1. |
| `docs/EXPERIMENT_PROTOCOL.md` | Giao thức thực nghiệm: protocol nào đang hiệu lực, phân chia tập, hạn chế đánh giá. |
| `docs/KIEM_CHUNG_PHAN_TAN_TAP_TRUNG.md` | Kiểm chứng bằng checkpoint: 2.400 lượt SHA-256, sai lệch gộp, tách BatchNorm. |
| `docs/DANH_GIA_DU_LIEU_MO_HINH_FEDAVG_2026-10-21.md` | Đánh giá dữ liệu, ảnh ngoài đồng, trao đổi trọng số. |
| `docs/GD4_NEN_LUONG_TU_HOA_2026-10-26.md` | Nén trọng số + lượng tử hóa int8 (chi phí truyền). |
| `docs/DATASET_V4.md` | Cách dựng release dữ liệu, nguồn & giấy phép, quy tắc loại ảnh. |
| `docs/TONG_HOP_FEDERATED_LEARNING.md` | Tài liệu tổng hợp đồ án (bản cũ). |
| `docs/REVIEW_HOAN_THIEN_2026-10-25.md` | Rà soát mức hoàn thiện theo 5 giai đoạn đề cương. |
| `docs/REPORT_WORD_WEB_2026-10-20.md` | Đối chiếu báo cáo Word ↔ báo cáo web. |
| `docs/NEXT_TRAINING_PLAN.md` | Kế hoạch tiếp theo: ảnh ngoài đời, bước cắt lá, train lại. |
| `docs/CONG_TU_CHOI_ANH_KHONG_PHAI_LA.md` | Cổng từ chối ảnh không phải lá cây (hạn chế đã biết). |
| `docs/REFERENCES_IEEE.md` | Danh mục tài liệu tham khảo IEEE. |
| `docs/HUONG_DAN_CHUP_ANH.md` | Hướng dẫn chụp ảnh lá cây để bổ sung dữ liệu ngoài đồng. |
| `PROJECT_STATUS.md` (gốc repo) | Trạng thái tổng thể dự án. |

## 7.3. File dữ liệu thô (không cần đọc, chỉ để đối chiếu)
- `artifacts/registry.json` — **nguồn số liệu duy nhất** mà web đọc. 25 model, 14 `web_visible`.
- `artifacts/client_shard_class_counts.json` — đếm ảnh từng nhóm × từng client.
- `artifacts/status_report.json` — trạng thái readiness + cổng.
- `artifacts/final_acceptance.json` — kết quả nghiệm thu (technical fail do 1 test timing; scientific blocked do thiếu dữ liệu/máy train).
- `web/static/samples/demo/catalog.json` — catalog 19 ảnh mẫu.

---

# MỤC 8 — MỘT TRANG TÓM TẮT (IN RA CẮT RA BÀN)

**Đồ án làm gì:** Nhận diện bệnh trên 38 nhóm cây trồng bằng **học liên kết** — dữ liệu ảnh **không bao giờ rời khỏi nơi nó được tạo ra**.

**Ba cách học:**
- **Tập trung**: gom hết ảnh về 1 chỗ → **96,86%**. Tốt nhất nhưng vi phạm điều kiện bài toán.
- **Phân tán (FedAvg)**: ảnh ở lại, chỉ gửi trọng số và gộp có trọng số → **91,16%**.
- **Học riêng**: 5 nơi tự học, không giao tiếp → **~50%** (macro-F1 0,27–0,37).

**Ba câu hỏi nghiên cứu:**
1. FedAvg gần tập trung không? → **Có, khi dữ liệu đồng đều** (kém 2–2,8 điểm); lệch nặng thì kém ~8 điểm.
2. Học chung hơn học riêng không? → **Có, +35 điểm**, lệch nặng thì **+54,5 điểm**.
3. Giữ được độ chính xác ngoài đồng không? → **Không** (47,58% trên PlantDoc, 10–17% hiện trường). **Hạn chế lớn nhất.**

**Bằng chứng kỹ thuật:** SHA-256 khớp từng bit (2.400 lượt/6 run) · Flower chạy thật 5 client · 14/14 phép so khớp tuyệt đối · 0 phần tử trùng ảnh · fail-closed (thiếu bằng chứng thì ẩn số) · cổng thắng tự đặt 0/8 → báo cáo cả kết quả âm.

**Câu chốt trước hội đồng:**
> "Các con số em vừa trình bày ở chương 4 là đo offline trên 4.613 ảnh kiểm định. Phần demo này chỉ chứng minh **hệ thống chạy đúng**: điều phối, phép gộp, và việc trọng số truyền qua mạng không sai một bit."
