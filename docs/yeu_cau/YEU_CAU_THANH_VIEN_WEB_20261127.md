# Yêu cầu tài liệu và thông số ứng dụng web cho báo cáo cuối

Hạn gửi: **trưa 29-11-2026** (báo cáo nộp 30-11). Gửi theo thứ tự ưu tiên; mục nào chưa làm thì ghi "chưa làm", không ước lượng số.

Quy ước chung:
- Mỗi con số kèm tệp gốc (log CSV / JSON hoặc ảnh chụp) và ngày đo.
- Không đổi, không huấn luyện lại các mô hình trong gói đã giao; không hiển thị số trên tập kiểm thử (số trên web là số tập kiểm định).
- Ảnh chụp không để lộ tên máy, đường dẫn thư mục cá nhân, tài khoản, email, tab trình duyệt khác.
- Không dùng ảnh của bộ Plant Pathology 2020 trong ảnh chụp; dùng ảnh lá tự chụp hoặc ảnh PlantVillage, ghi rõ nguồn ảnh mẫu. Không dùng ảnh thuộc tập kiểm thử.
- Không viết "int8 nhanh hơn"; độ trễ fp32 và int8 chỉ được mô tả là "tương đương" trừ khi số đo cho thấy khác.

Liên hệ với nhận xét đợt 3 (phần thuộc về web):
- "Chạy ít nhất một thuật toán trên Flower độc lập và demo với 2 client thật": mục 2.3.
- "Đo độ trễ int8 trên thiết bị đích": mục 2.5.
- "N5.4 chưa có đường dẫn và hướng dẫn tái lập": mục 2.1 và 2.6.
- Các nhận xét còn lại (mục 4.3 / Bảng 4.2, cổng thắng và khoảng tin cậy, seed của SCAFFOLD, EXT-FINAL, FedBN cá nhân hoá, chẩn đoán lượng tử hoá tĩnh, khung bài báo) do nhóm viết báo cáo và nhóm huấn luyện xử lý; thành viên web không cần làm.

---

## Ưu tiên 1 (bắt buộc cho mục 6.4)

### 1.1. Xác nhận mô hình đang chạy
- Đã đổi mô hình mặc định sang **SCAFFOLD, α = 0,1, seed 42, fp32** chưa; ngày đổi.
- Gói mô hình đang nạp: tên gói và mã băm SHA-256 của `import_manifest.json` (bản trong kho mã: `5b21a33d04fca8a0...`); mã băm bản lưu SCAFFOLD mà web nạp (bản trong gói: `4817fbaceff086a6...`). Nếu khác, ghi rõ web đang dùng gói nào.
- Danh sách mô hình **đang hiển thị** trên web (bản 23-11 hiện 9 mô hình; gói giao 16 mô hình; lần đối chiếu trước kiểm 13 mô hình): số lượng, tên từng mô hình, fp32 hay int8. Mô hình nào trong 16 không hiển thị thì ghi lý do.
- Nhãn bản int8 hiển thị đúng nguyên văn: "int8 động, chỉ lớp Linear (classifier); các lớp conv vẫn fp32".
- Chép dạng chữ (không chỉ ảnh) các chỉ số web hiển thị cho SCAFFOLD fp32 và SCAFFOLD int8. Số trong gói để đối chiếu, trên tập kiểm định 4.613 ảnh:
  - fp32: độ chính xác 0,9207; macro-F1 0,9013; macro-F1 PlantDoc 0,4834;
  - int8 (đánh giá từng ảnh): độ chính xác 0,9220; macro-F1 0,9035; macro-F1 PlantDoc 0,4844.
  Web hiển thị số khác thì ghi lại nguyên trạng, không tự sửa.

### 1.2. Ảnh chụp màn hình (PNG, rộng từ 1600 px, chụp SAU khi đổi sang SCAFFOLD)
1. Trang chẩn đoán: một ảnh lá, kết quả dự đoán và xác suất, nhãn mô hình (thuật toán, α, seed, fp32), chỉ số của mô hình trên tập kiểm định.
2. Cùng ảnh lá đó với bản int8 (thấy rõ nhãn bắt buộc của int8).
3. Trang so sánh / danh sách mô hình (nếu có).
4. Trang "Cộng đồng tham gia".
5. Trang "Đo qua mạng".
6. Trang thông tin mô hình / phạm vi bằng chứng ("chỉ tập kiểm định") nếu có.

Mỗi ảnh ghi kèm: ngày chụp, trang nào, mô hình đang chọn, nguồn ảnh lá mẫu.

### 1.3. Kiểm thử và cổng hiển thị
- Kết quả chạy bộ kiểm thử tự động mới nhất: số bài kiểm, số đạt / không đạt, lệnh chạy, ngày chạy (đính kèm log).
- Xác nhận cổng hiển thị mô hình đang bật: kiểm mã băm bản lưu, thứ tự 38 lớp, mã tiền xử lý, bài chạy thử trên ảnh mẫu; log của lần kiểm sau khi đổi sang SCAFFOLD.
- Xác nhận tiền xử lý trên web vẫn là `canonical_v1` của gói: ảnh có kênh trong suốt ghép trên nền đen, đổi về RGB, 224 × 224, chuẩn hoá trung bình / độ lệch chuẩn ImageNet, không tăng cường.
- Web có cảnh báo khi ảnh không phải lá / ngoài miền không (ảnh chụp nếu có). Không có thì ghi "không có".

---

## Ưu tiên 2 (mô tả hệ thống cho Chương 6)

### 2.1. Kiến trúc
- Công nghệ phía giao diện, phía máy chủ, thư viện suy luận (PyTorch / TorchScript / ONNX Runtime ...), kèm phiên bản.
- Sơ đồ thành phần (vẽ tay hoặc ảnh cũng được): giao diện, máy chủ web, dịch vụ mô hình, nơi lưu gói mô hình, luồng một yêu cầu dự đoán.
- Danh sách API chính (đường dẫn, đầu vào, đầu ra).
- Cách chạy: yêu cầu môi trường, lệnh khởi động, cách nạp gói mô hình mới.
- Mã nguồn web: đường dẫn kho mã, nhánh và mã commit đang chạy.
- Ứng dụng chạy cục bộ hay đã đưa lên mạng (nếu có địa chỉ công khai thì gửi).

### 2.2. Trang "Cộng đồng tham gia" (học liên kết lớp cuối trong trình duyệt, 38.950 tham số)
- Phần trích đặc trưng là mô hình nào, chạy ở trình duyệt hay máy chủ; xác nhận 38.950 = 1024 × 38 + 38 (lớp cuối 1024 → 38 lớp).
- Thuật toán tổng hợp ở máy chủ (FedAvg hay khác), mỗi người tham gia huấn luyện bao nhiêu bước / epoch.
- Ảnh của người dùng có rời trình duyệt không; chỉ gửi tham số hay gửi gì khác.
- Có kiểm cập nhật xấu / giới hạn người tham gia không.
- Mỗi lần gửi cập nhật là bao nhiêu byte (nếu gửi 38.950 tham số fp32 thì khoảng 155.800 byte); gửi số đo thật từ log.
- Đã chạy thật chưa: số người / thiết bị tham gia, số vòng, kết quả trước và sau (nếu có), đo trên tập nào, kèm log. Chưa chạy thật thì ghi "chưa chạy thật".

### 2.3. Trang "Đo qua mạng" và demo học liên kết qua mạng thật (N4.4; Flower độc lập)
- Trang này đo gì: độ trễ mạng, thời gian một vòng, dung lượng gửi / nhận, hay khác.
- **Flower độc lập** nghĩa là: chạy chế độ triển khai của Flower (1 SuperLink + mỗi client một SuperNode / tiến trình riêng, trên máy riêng), mỗi client tự giữ phần dữ liệu và seed của mình. Chế độ mô phỏng (`run_simulation`, mọi client trong một tiến trình) **không** tính, vì kiểm chứng tương đương đã làm theo cách đó. Ghi phiên bản flwr (lần kiểm chứng trước dùng 1.42.0).
- Thuật toán: tối thiểu FedAvg; số vòng ít cũng được (ví dụ 5 vòng). Nếu chạy được, thêm một thuật toán chịu non-IID (ví dụ FedProx) là điểm cộng.
- Bằng chứng cần gửi: log của máy chủ (mỗi vòng nhận cập nhật từ những client nào) và log riêng của từng client (mã client, số ảnh của client, thời gian huấn luyện cục bộ), dấu thời gian khớp nhau; một ảnh chụp các thiết bị / cửa sổ đang chạy. Che địa chỉ IP và tên máy.
- Không yêu cầu kết quả trùng khớp từng bit với lượt mô phỏng; chỉ ghi lại độ chính xác từng vòng như số đo được.
- Thiết lập demo: số client, loại thiết bị (chỉ ghi loại, ví dụ "2 laptop, 1 điện thoại"), kiểu mạng (LAN, Wi-Fi, Internet), có dùng Flower không (phiên bản), mô hình và dữ liệu mỗi client dùng, số vòng.
- Yêu cầu N4.4 là 2–3 thiết bị thật đóng vai client; dưới 2 thiết bị thật thì báo cáo vẫn ghi N4.4 "chưa thực hiện".
- Dữ liệu huấn luyện của client chỉ lấy từ phần huấn luyện của bộ dữ liệu; ghi rõ tập dùng để đo độ chính xác. Số của demo chỉ minh hoạ, không so với các bảng kết quả chính.
- Log thô có dấu thời gian (CSV / JSON): độ chính xác mỗi vòng, thời gian mỗi vòng, số byte gửi lên và tải xuống mỗi vòng, lỗi / mất kết nối nếu có. Để tự kiểm: nếu gửi toàn bộ trạng thái mô hình fp32 như các lượt huấn luyện chính thì mỗi chiều, mỗi client, mỗi vòng khoảng 6,28 MB (6.275.944 byte).
- Lệnh chạy và mã commit.
- Ghi rõ nếu các client thực chất chạy trên cùng một máy (mô phỏng) để báo cáo mô tả đúng.

### 2.4. Mô hình tham chiếu MobileNetV2 (Hugging Face)
- Tên chính xác của mô hình trên Hugging Face (mã repo), tác giả, giấy phép, đường dẫn (để đưa vào tài liệu tham khảo).
- Mô hình này huấn luyện trên tập nào, bao nhiêu lớp, ánh xạ sang 38 lớp của đề tài thế nào.
- Có số đo nào của nhóm trên tập kiểm định của đề tài không; nếu chỉ có số do tác giả công bố thì ghi rõ.
- Trên web có nhãn "mô hình ngoài, không phải của đề tài" không (ảnh chụp).

### 2.5. Độ trễ suy luận trên thiết bị đích (nhận xét đợt 3)
- fp32 và int8 của SCAFFOLD, đo **cùng giao thức với bảng lượng tử hoá của báo cáo** để so được: TorchScript, batch 1, đầu vào 1 × 3 × 224 × 224, 20 lần chạy khởi động, 200 lần đo, 1 luồng và 4 luồng, không tính tiền xử lý; báo trung vị (và p95 nếu có) theo ms. Ghi đo ở máy chủ web hay trên thiết bị người dùng; loại CPU / thiết bị (báo cáo chỉ ghi chung, không nêu tên máy). Số tham chiếu trong báo cáo (1 luồng, CPU máy phát triển): SCAFFOLD fp32 8,21 ms, int8 8,25 ms.
- Riêng thời gian cả một yêu cầu dự đoán trên web (tải ảnh, tiền xử lý, suy luận, trả kết quả): báo tách riêng, không trộn với số trên.
- "Thiết bị đích" là nơi mô hình thật sự suy luận khi người dùng dùng web: máy chủ web đang chạy (nếu khác máy phát triển), hoặc điện thoại / máy nhúng / trình duyệt nếu suy luận chạy ở đó. Ghi rõ đo ở đâu. Đo trên chính máy phát triển thì không giải quyết được nhận xét, nhưng vẫn gửi và ghi rõ.
- Không cần chẩn đoán lượng tử hoá tĩnh; việc đó thuộc nhóm huấn luyện.

### 2.6. Hướng dẫn tái lập phần web (N5.4)
- README cài đặt và chạy được từ đầu trên máy mới: yêu cầu môi trường, lệnh cài, lệnh nhập gói mô hình (`scripts/import_pc_package.py ...`), lệnh khởi động, lệnh chạy bộ kiểm thử. Gửi đường dẫn tệp README trong kho mã (nhánh, commit) để báo cáo trích vào cột "Mục" của N5.4.

---

## Ưu tiên 3 (có thì tốt, không bắt buộc)

### 3.1. Đối chiếu lại 3 mô hình chưa kiểm
- Chỉ làm nếu ba mô hình FedProx, MOON, SCAFFOLD-BN được đưa lên web: chạy lại bước đối chiếu tập kiểm định như lần 117 phép so (lệnh trong `kiem_lai_web/README_KIEM_LAI.md` của gói), gửi `KIEM_LAI_VALIDATION.csv` / `.json` mới (số phép so, số phép lệch ngoài dung sai 0,002). Chỉ đánh giá, không huấn luyện. Không kịp trước hạn thì báo cáo giữ 117 phép so trên 13 mô hình.

### 3.2. Tài liệu bàn giao
- Tài liệu bàn giao, cấu trúc thư mục (README ở mục 2.6).
- Danh sách thư viện chính kèm phiên bản và giấy phép.
- Hạn chế đã biết, lỗi chưa sửa, việc chưa làm của phần web.
- Phần việc web do thành viên nào thực hiện (cho mục phân công, nếu báo cáo có).
