# Giải thích kỹ thuật các phương pháp trong web: công thức và mục đích

> **Dùng khi:** hội đồng hỏi "phương pháp này làm gì, công thức thế nào, cài ra sao". File này đi **từng phương pháp** xuất hiện trên web, ở phần lý thuyết (Chương 3) lẫn các trang Demo, theo một khuôn cố định: **để làm gì → ý tưởng → công thức → cài trong đồ án → hiện ở đâu trên web → lưu ý khi trình bày**.
>
> **Nguồn:** mã trong `src/`, `web/`, `scripts/` và đặc tả của nhóm huấn luyện trong `docs/pc_v3_ket_qua/`. Số nào có ghi nguồn thì đã đối chiếu; chỗ nào là mặc định của mã mà nhóm huấn luyện có thể đã đổi thì ghi rõ "mặc định của mã".
>
> **Công thức** viết bằng LaTeX (`$...$`); xem bằng VS Code, Cursor hay GitHub là hiện đúng. Mỗi công thức có một câu "đọc là" bằng lời.

---

## 0. Bản đồ: phương pháp nào, ở đâu trên web, để làm gì

| Phương pháp | Hiện ở đâu trên web | Để làm gì |
|---|---|---|
| Centralized (AdamW, SGD) | 3.1, 4.1 | **Mức trần**: học khi gom hết ảnh về một chỗ |
| FedAvg | 3.2, 4.1, Chẩn đoán, Đo qua mạng | **Hệ thống cần xây**: học chung mà ảnh ở lại từng nơi |
| Local-only | 3.1, 4.1, Chẩn đoán (tab Local only) | **Mức sàn**: mỗi nơi tự học một mình |
| Chia ảnh kiểu Dirichlet (α) | 2.2, 4.7 | Tạo dữ liệu lệch giữa các nơi một cách đo được |
| FedProx, SCAFFOLD, FedBN, MOON, SCAFFOLD-BN | 3.3 (SCAFFOLD còn là mô hình chính ở Chẩn đoán) | Thử sửa điểm yếu của FedAvg khi dữ liệu lệch |
| Top-1, Macro-F1, độ đúng loại cây | 3.5, 4.1 | Chấm điểm mô hình |
| Khoảng tin cậy, McNemar, t ghép cặp, Holm | 3.5, 4.2, 3.3 | Biết chênh lệch là thật hay do may rủi |
| Softmax, ECE, nhiệt độ | 4.4, Chẩn đoán | Xác suất hiển thị có đáng tin không |
| Nén khi truyền, lượng tử hoá int8 | 4.6, Chẩn đoán (bản int8) | Giảm dung lượng gửi và dung lượng mô hình |
| SHA-256, kiểm tra cập nhật, cắt chuẩn, DP | Phụ lục, Đo qua mạng, Cộng đồng | Chứng minh dữ liệu truyền không bị sửa; chống cập nhật xấu |
| Grad-CAM | Chẩn đoán | Cho thấy mô hình nhìn vào đâu |
| Mô hình PlantVillage ngoài | Chẩn đoán (tab PlantVillage) | Một mốc so sánh không do đồ án huấn luyện |
| Học lớp cuối trong trình duyệt | Demo Cộng đồng | Người dùng thật tham gia làm client |
| Flower | Demo Đo qua mạng, Phụ lục D | Chạy học liên kết qua mạng thật, đo cái gì đã đi qua mạng |

**Bảng ký hiệu dùng xuyên suốt**

| Ký hiệu | Nghĩa |
|---|---|
| $K$ | số client (ở đây $K=5$) |
| $n_k$, $n=\sum_k n_k$ | số ảnh học của client $k$, tổng số ảnh học |
| $p_k=n_k/n$ | hệ số gộp của client $k$ |
| $w$, $w_t$ | vector toàn bộ trọng số mô hình; $w_t$ là mô hình chung ở vòng $t$ |
| $w_k$ | mô hình của client $k$ sau khi học tại chỗ |
| $\Delta_k=w_k-w_t$ | "độ dời" client $k$ tạo ra trong vòng |
| $F_k(w)$ | mất mát trung bình của mô hình $w$ trên ảnh của client $k$ |
| $F(w)=\sum_k p_kF_k(w)$ | mất mát trên toàn bộ ảnh (nếu gom lại) |
| $\eta$ | tốc độ học (learning rate) |
| $z$ | logit (đầu ra thô của mô hình, trước softmax) |

---

# PHẦN A — NỀN TẢNG CHUNG

## A1. Mô hình: MobileNetV3-Small, 38 nhóm

- **Để làm gì:** một mạng nhận ảnh một chiếc lá và cho ra điểm số cho 38 nhóm (cây × tình trạng). Chọn bản **nhỏ** để có thể chạy trên điện thoại và để gửi trọng số qua mạng không tốn.
- **Cấu trúc** (torchvision, `src/model/mobilenetv3.py`):
  `features` (chuỗi khối tích chập, đầu ra 576 kênh × 7 × 7) → `avgpool` (trung bình không gian, ra vector 576) → `classifier`: `Linear 576→1024` → `Hardswish` → `Dropout` → `Linear 1024→38`.
- **Số tham số:** **1.556.806** (đã đếm bằng `create_model(38)`). Lớp cuối `classifier[3]` có $38\times1024+38=38.950$ tham số (155.800 byte float32); phần này là phần học trong Demo Cộng đồng.
- **Khởi tạo:** trọng số ImageNet-1K rồi thay lớp cuối bằng 38 đầu ra (`create_model(pretrained=True)`). Dùng ImageNet để học nhanh hơn và cao hơn từ đầu; mọi cách (Centralized, FedAvg, Local-only) bắt đầu từ **cùng một $W_0$** để so sánh công bằng.
- **Hiện ở:** 3.4 "Mô hình và thiết lập thí nghiệm".

## A2. Tiền xử lý ảnh `canonical_v1`

- **Để làm gì:** mọi nơi (huấn luyện, web, trình duyệt) phải đưa ảnh vào mô hình **đúng một cách**, nếu không điểm số lệch.
- **Các bước:** đọc ảnh sang RGB (xoay theo EXIF, dán nền đen cho ảnh trong suốt) → resize **trực tiếp** 224×224 (bilinear, có khử răng cưa) → chia 255 để về $[0,1]$ → chuẩn hoá từng kênh:

$$x'_c=\frac{x_c-\mu_c}{\sigma_c},\qquad \mu=(0.485,0.456,0.406),\ \sigma=(0.229,0.224,0.225)$$

  *Đọc là:* trừ đi trung bình ImageNet rồi chia độ lệch chuẩn ImageNet, từng kênh màu.
- **Lưu ý khi bị hỏi:** resize vuông có thể làm méo tỉ lệ, và mô hình **không tự tìm lá** trong ảnh nhiều lá, nên ảnh đưa vào phải là một chiếc lá đã cắt. Trình duyệt tự cài lại bộ lọc resize của PIL (cố định 22 bit) để khớp từng byte với PyTorch (`web/static/js/core/community-math.js`, được kiểm bằng `tests/test_community_js.py`); dùng resize có sẵn của trình duyệt thì đo được đã làm đổi dự đoán ở 2/49 ảnh.
- **Hiện ở:** Chương 2 (định nghĩa tập), 3.4.

## A3. Hàm mất mát và huấn luyện

**Softmax và cross-entropy.** Với logit $z\in\mathbb R^{38}$ của một ảnh có nhóm đúng $y$:

$$p_c=\frac{e^{z_c}}{\sum_j e^{z_j}},\qquad \ell(z,y)=-\log p_y$$

*Đọc là:* softmax biến điểm thô thành xác suất cộng bằng 1; mất mát là $-\log$ của xác suất mô hình gán cho nhóm đúng, càng chắc đúng thì mất mát càng nhỏ. Đạo hàm theo logit rất gọn: $\partial\ell/\partial z_c=p_c-\mathbb 1[c=y]$.

**Mất mát của một batch** (`src/training/loop.py::train_epoch`): cross-entropy có label smoothing, có trọng số từng mẫu, chuẩn hoá theo tổng trọng số của batch:

$$\mathcal L=\frac{\sum_i w_i\,\mathrm{CE}_\varepsilon(z_i,y_i)}{\sum_i w_i}$$

Trọng số $w_i$ dùng để **cân bằng hai miền**: tổng trọng số của ảnh phòng thí nghiệm bằng tổng của ảnh ngoài đồng, để vài nghìn ảnh PlantDoc không bị 54.244 ảnh PlantVillage nhấn chìm. (Cách này ghi ở 3.4 của web; công thức chính xác của từng gói nằm trong `resolved_config` của checkpoint do nhóm huấn luyện ghi.)

**Hai bộ tối ưu:**

$$\text{SGD: } w\leftarrow w-\eta\,(\nabla\mathcal L+\lambda w)\qquad\text{AdamW: } w\leftarrow w-\eta\Big(\frac{\hat m}{\sqrt{\hat v}+\epsilon}+\lambda w\Big)$$

*Đọc là:* SGD đi ngược hướng đạo hàm một đoạn $\eta$; AdamW tự điều chỉnh bước đi theo từng tham số (dùng trung bình đà $\hat m$ và trung bình bình phương đạo hàm $\hat v$), $\lambda$ là suy giảm trọng số (weight decay).

**Cấu hình gói PC v3 đang chạy trên web** (nguồn: `docs/EXPERIMENT_PROTOCOL.md`, `docs/pc_v3_ket_qua/configs/fedavg_spec_q18.json`): FedAvg = **40 vòng**, mỗi vòng **1 epoch** cục bộ, SGD $\eta=0.01$, **không động lượng**, $\lambda=10^{-4}$, batch 32, AMP; Centralized AdamW = $\eta=10^{-3}$, $\lambda=10^{-4}$, batch 32, 35 epoch.

## A4. Chia ảnh non-IID bằng Dirichlet

- **Để làm gì:** mô phỏng "mỗi nơi chỉ có một phần các nhóm bệnh" bằng **một con số duy nhất $\alpha$**, để vẽ được đường cong "lệch càng nặng thì kết quả thay đổi thế nào".
- **Cách chia** (`src/data/dirichlet_split.py`): với **mỗi nhóm bệnh $c$**, bốc một vector tỉ lệ cho $K$ client

$$q_c=(q_{c,1},\dots,q_{c,K})\sim\mathrm{Dirichlet}(\alpha,\dots,\alpha)$$

  rồi chia **các nhóm ảnh** (mỗi nhóm = một chiếc lá hay một cảnh chụp) của nhóm bệnh $c$ cho các client theo tỉ lệ $q_c$ (làm tròn bằng phân bổ số nguyên).
- **$\alpha$ nói lên điều gì.** Trung bình mỗi phần là $1/K=0.2$, độ lệch chuẩn của một phần là $\sqrt{\frac{(1/K)(1-1/K)}{K\alpha+1}}$:
  - $\alpha=100$: độ lệch chuẩn $\approx0.018$, tức mỗi client nhận khoảng 20% ± 2% của từng nhóm, gần như **đều**;
  - $\alpha=0.1$: độ lệch chuẩn $\approx0.33$ (gấp 1,6 lần chính trung bình), tức nhiều nhóm gần như **dồn hết vào một vài client**.
- **Bốn bảo đảm của bộ chia:** (1) *nguyên khối theo nhóm ảnh*: ảnh gần trùng của cùng một lá không bị chia ra hai nơi; (2) *bảo toàn đủ*: tổng ảnh các client bằng tổng ảnh đem chia; (3) *không trùng, không mất*; (4) *tất định*: cùng hạt giống cho cùng phép chia trên mọi máy. Client nào ít hơn mức tối thiểu thì được bù bằng cách chuyển nguyên nhóm ảnh từ client lớn nhất.
- **Ba loại lệch** (docstring của bộ chia): *lệch nhãn* (Dirichlet theo nhóm bệnh, loại chính); *lệch số lượng* (khối lượng ảnh mỗi client $\sim\mathrm{Dirichlet}$, nhãn bên trong giữ như toàn cục); *lệch đặc trưng* (mỗi client một phép biến đổi miền ảnh khi nạp, không phải phép chia mẫu). Nhóm huấn luyện đặt tên hai kịch bản ở "phase D" là `qs` (lệch số lượng) và `ss` (lệch đặc trưng).
- **Số ở gói đang chạy:** $\alpha=0.1$, $K=5$, hạt giống 42, $n_k=5.434\ /\ 7.858\ /\ 5.376\ /\ 8.495\ /\ 10.075$ (tổng 37.238 ảnh học). Quét 5 mức $\alpha\in\{100,10,1,0.5,0.1\}$.
- **Hiện ở:** 2.2, 2.3 (heatmap 38 nhóm × 5 client), 4.7.

## A5. Đo mức lệch của một phép chia

(`src/data/metrics.py`) Với client $c$ có phân bố nhãn $p_c$ và phân bố toàn cục $p_g$ trên $38$ nhóm:

| Chỉ số | Công thức | Nghĩa |
|---|---|---|
| Độ lệch toàn phần (TVD) | $\tfrac12\sum_j\lvert p_{c,j}-p_{g,j}\rvert\in[0,1]$ | phần xác suất "phải dời đi" để $p_c$ thành $p_g$ |
| KL | $\sum_j p_{c,j}\log\frac{p_{c,j}}{p_{g,j}}$ | khác biệt có hướng, không đối xứng |
| **Jensen–Shannon** | $\tfrac12\mathrm{KL}(p_c\Vert m)+\tfrac12\mathrm{KL}(p_g\Vert m),\ m=\tfrac{p_c+p_g}2$ | đối xứng, trong $[0,1]$ với log cơ số 2; **số web hiển thị ở 2.2** |
| Entropy | $H(p_c)=-\sum_j p_{c,j}\log_2p_{c,j}$ | tối đa $\log_2 38$; càng thấp càng dồn vào ít nhóm |
| Gini khối lượng | Gini của $(n_1,\dots,n_K)$ | 0 = các client bằng nhau |
| Số nhóm có mặt / vắng | $\#\{j:p_{c,j}>0\}$ | nhóm vắng thì Local-only chắc chắn không nhận ra |

*Dùng để làm gì:* biến câu "dữ liệu lệch" thành con số đối chiếu giữa các kiểu chia (12 kịch bản ở Chương 2).

---

# PHẦN B — BA CÁCH HUẤN LUYỆN (Chương 3, mục 3.1 và 3.2)

## B1. Centralized — mức trần

- **Để làm gì:** cho biết kết quả tốt nhất có thể khi **gom hết ảnh về một máy**. Học liên kết cố gắng tiến gần mức này mà không phải gom ảnh. Đây là cái thước, không phải thứ đồ án triển khai (vì phải gom ảnh).
- **Công thức:** giải bài toán thông thường

$$\min_w F(w)=\frac1n\sum_{i=1}^{n}\ell\big(f_w(x_i),y_i\big)$$

- **Hai bản** (id `centralized` = AdamW, `centralized_sgd`): AdamW là cách quen dùng; **SGD dùng cùng bộ tối ưu với client** để khoảng cách với FedAvg là do *cách phân tán dữ liệu* chứ không phải do bộ tối ưu khác nhau.
- **Hiện ở:** 3.1, 4.1 (cột trần), 4.2.

## B2. FedAvg — hệ thống cần xây

- **Để làm gì:** nhiều nơi cùng huấn luyện **một mô hình chung** mà **ảnh không rời nơi tạo ra nó**. Chỉ trọng số đi qua mạng.
- **Một vòng** (`src/federated/strategy.py`, `server_app.py`):
  1. Máy chủ gửi $w_t$ xuống mọi client.
  2. Client $k$ đặt $w_k\leftarrow w_t$ rồi học $E$ epoch trên **ảnh của riêng nó**: với mỗi batch $B$, $w_k\leftarrow w_k-\eta\nabla\ell(w_k;B)$.
  3. Client gửi $w_k$ và $n_k$ lên.
  4. Máy chủ gộp:

$$\boxed{\,w_{t+1}=\sum_{k=1}^{K}\frac{n_k}{n}\,w_k=w_t+\sum_{k}p_k\Delta_k\,}$$

  *Đọc là:* trung bình có trọng số theo số ảnh; nơi nhiều ảnh hơn thì đóng góp nhiều hơn. Chia đều 5 nơi thì mỗi nơi 20%.
- **Quy tắc BatchNorm trong phép gộp:** tensor số thực (`weight`, `bias`, `running_mean`, `running_var`) lấy trung bình có trọng số; bộ đếm nguyên `num_batches_tracked` lấy **giá trị cha cộng tổng phần tăng** của các client (nếu cộng thẳng sẽ đếm giá trị cha $K$ lần).
- **Tính chính xác:** cộng dồn bằng **float64**, kiểm tra hình dạng và giá trị hữu hạn từng tensor, từ chối nếu $n_k\le0$ hay có NaN/Inf.
- **Vì sao gộp không gây sai số.** Nếu mỗi client chỉ đi **một bước gradient trên toàn bộ ảnh của nó** thì $\Delta_k=-\eta\nabla F_k(w_t)$ và

$$w_{t+1}=w_t-\eta\sum_kp_k\nabla F_k(w_t)=w_t-\eta\nabla F(w_t)$$

  đúng bằng một bước của Centralized (gọi là FedSGD). Đồ án đã kiểm: `artifacts/aggregation_equivalence.json` ghi "phép gộp không gây sai số; chênh lệch so với tập trung chỉ xuất hiện khi mỗi client chạy **nhiều hơn một bước cục bộ trên dữ liệu lệch**" — tức do học cục bộ, không do truyền hay gộp.
- **Vì sao kém đi khi dữ liệu lệch (client drift).** Với nhiều bước cục bộ, $w_k$ trôi về nghiệm riêng $w_k^{\star}$ của client $k$. Trung bình các nghiệm riêng khác nghiệm chung:

$$\sum_kp_k\,w_k^{\star}\;\neq\;w^{\star}=\arg\min_wF(w)$$

  Dữ liệu càng lệch thì các $w_k^{\star}$ càng xa nhau và phép trung bình càng "loãng". Ngoài ra thống kê BatchNorm tính theo dữ liệu riêng của mỗi nơi nên cũng khác nhau.
- **Chi phí truyền thông:** mỗi client mỗi chiều mỗi vòng gửi **6.275.944 byte**; 40 vòng × 5 client × 2 chiều $\approx2.510$ MB, bằng **3,1×** dung lượng ảnh thô (806 MB) — nguồn `KET_QUA_TONG_HOP_PC.md`. Nghĩa là học liên kết **không tiết kiệm băng thông** trong cấu hình này; lợi ích là ảnh không rời client.
- **Hiện ở:** 3.2 (4 bước + công thức), 4.1, Chẩn đoán, Đo qua mạng, sơ đồ động ở Chương 1.

## B3. Local-only — mức sàn

- **Để làm gì:** cho thấy một nơi tự học một mình thiếu gì. Có **5 mô hình** (Local 00–04), mỗi cái học riêng trên ảnh của một client, **không trao đổi trọng số**.
- **Công thức:** $\min_w F_k(w)$, tách riêng cho từng $k$.
- **Vì sao nhóm vắng thì nhận 0%.** Nếu client $k$ không có ảnh nhóm $c$ thì với mọi mẫu của nó $y\ne c$, nên $\partial\ell/\partial z_c=p_c>0$ luôn đẩy logit $z_c$ xuống: mô hình học "không bao giờ chọn $c$". Điểm của nhóm đó bằng 0 là hệ quả toán học, không phải lỗi huấn luyện.
- **Hiện ở:** 3.1, 4.1 (bảng 5 dòng Local), 2.3 (ô trống 0 ảnh), Chẩn đoán (tab Local only).

---

# PHẦN C — THUẬT TOÁN CHỊU DỮ LIỆU LỆCH (Chương 3, mục 3.3)

**Khung chung** (`src/federated/algorithms.py`): mỗi thuật toán là một biến thể của vòng FedAvg ở bốn điểm móc: `start_state` (client bắt đầu vòng với trạng thái nào), `make_hooks` (mất mát phụ hay chỉnh gradient khi học), `after_local` (cập nhật trạng thái riêng của client), `aggregate` (máy chủ gộp). Chỉ **tham số học được** (`named_parameters`) chịu hiệu chỉnh; bộ đệm BatchNorm vẫn gộp như FedAvg (trừ FedBN).

**Siêu tham số nhóm huấn luyện đã dùng** (`docs/pc_v3_ket_qua/docs/specs/S5_SPEC.md`, `PHASE_C_SPEC_PC.md`): FedProx $\mu=0.01$; MOON $\mu=1.0$, $\tau=0.5$; chọn bằng dò trên hạt giống 41 (lưới FedProx $\mu\in\{0.001,0.01,0.1\}$, MOON $\mu\in\{0.1,1,5\}$), không dò thêm sau đó.

## C1. FedProx

- **Để làm gì:** giữ mô hình học tại chỗ **không đi quá xa** mô hình chung, giảm client drift.
- **Công thức** (Li và cộng sự, MLSys 2020): client giải

$$\min_w\;F_k(w)+\frac{\mu}{2}\,\lVert w-w_t\rVert^2$$

  *Đọc là:* thêm một "dây kéo" về mô hình chung; $\mu$ càng lớn dây càng ngắn. Đạo hàm thêm vào $\mu(w-w_t)$.
- **Cài đặt:** `ProxHooks.extra_loss` cộng $\tfrac\mu2\sum\lVert p-p_{\text{anchor}}\rVert^2$ trên tham số học được. $\mu=0$ cho đúng FedAvg (đã có kiểm thử trung tính).
- **Chi phí thêm:** không có byte truyền thêm.

## C2. SCAFFOLD

- **Để làm gì:** **sửa hướng đi** của client bằng một ước lượng "hướng trôi", để mỗi bước cục bộ gần với hướng của toàn hệ thống. Đây là thuật toán được **chọn làm mô hình chính ở trang Chẩn đoán** (α = 0,1, hạt giống 42, vòng 40) theo luật chọn triển khai ghi trước trên tập kiểm định; **không** vì nó thắng cổng (xem C6).
- **Công thức** (Karimireddy và cộng sự, ICML 2020, phiên bản II): máy chủ giữ biến điều khiển $c$, mỗi client giữ $c_k$ (cùng kích thước tham số học được, khởi tạo 0). Mỗi bước cục bộ **cộng $(c-c_k)$ vào gradient**:

$$w_k\leftarrow w_k-\eta\big(g_k(w_k)+c-c_k\big)$$

  Sau $K_s$ bước cục bộ, client cập nhật biến của mình, máy chủ cập nhật biến chung:

$$c_k^{+}=c_k-c+\frac{1}{K_s\,\eta}\,(w_t-w_k),\qquad c\leftarrow c+\sum_kp_k\,(c_k^{+}-c_k)$$

  *Đọc là:* $c_k$ là gradient trung bình mà client $k$ thực sự đã đi; $c$ là trung bình của cả hệ thống; hiệu $c-c_k$ là "client này lệch khỏi số đông bao nhiêu", được trừ bù ở mỗi bước.
- **Cài đặt:** `Scaffold`, `ScaffoldHooks.adjust_gradients`. Khi dùng động lượng, tích $K_s\eta$ thay bằng tổng độ dời thật $\eta\sum_{t=1}^{K_s}\frac{1-m^t}{1-m}$ (`momentum_displacement_steps`), vì bộ tối ưu của client làm mới mỗi vòng. Công thức vẫn là xấp xỉ (giả định gradient không đổi trong vòng, bản gốc phân tích cho SGD thuần). Biến điều khiển được trung bình theo $n_k$, cùng trọng số với phép gộp mô hình.
- **Chi phí thêm:** mỗi vòng gửi thêm $c$ xuống và $\Delta c_k$ lên, **mỗi chiều thêm 6.227.224 byte** (xấp xỉ gấp đôi tổng lưu lượng của FedAvg).
- **Lưu ý:** ở α = 0,1 SCAFFOLD dao động mạnh giữa các hạt giống (cổng thắng không cho thêm hạt giống sau khi đã có kết quả, nên độ ổn định chưa được kiểm thêm).

## C3. FedBN

- **Để làm gì:** thống kê BatchNorm phụ thuộc vào **nguồn ảnh** của từng nơi, nên đừng ép mọi nơi dùng chung.
- **Công thức** (Li và cộng sự, ICLR 2021): tách tham số thành hai nhóm; phần **không phải BN** gộp như FedAvg, phần **BN** (cả `weight`, `bias`, `running_mean`, `running_var`) **ở lại từng client**:

$$w^{\text{non-BN}}_{t+1}=\sum_kp_k\,w_k^{\text{non-BN}},\qquad \text{mô hình cá nhân hoá của }k:\ \big(w^{\text{non-BN}}_{t+1},\ \text{BN}_k\big)$$

- **Điểm hay bị hiểu nhầm:** FedBN **không có một mô hình chung duy nhất**. Để so với các cách khác, mã vẫn gộp BN theo FedAvg để có "mô hình máy chủ"; đó **không phải** mô hình cá nhân hoá của FedBN. Vì vậy nhóm huấn luyện chấm FedBN bằng chỉ số riêng $\mathrm{CDR}$ (xem E7) trên mô hình cá nhân hoá, bên cạnh số của mô hình máy chủ.
- **Chi phí thêm:** không có (BN không gửi đi, còn ít hơn).

## C4. MOON

- **Để làm gì:** ép **cách mô hình nhìn ảnh** (biểu diễn đặc trưng) của client gần với mô hình chung, thay vì ép trọng số.
- **Công thức** (Li, He, Song, CVPR 2021): gọi $z$ là biểu diễn 1024 chiều (đầu ra Hardswish của `classifier[1]`) của mô hình đang học, $z_{\text{glob}}$ của mô hình chung, $z_{\text{prev}}$ của mô hình **cục bộ vòng trước**:

$$\ell_{\text{con}}=-\log\frac{e^{\mathrm{sim}(z,z_{\text{glob}})/\tau}}{e^{\mathrm{sim}(z,z_{\text{glob}})/\tau}+e^{\mathrm{sim}(z,z_{\text{prev}})/\tau}},\qquad \ell=\ell_{\text{CE}}+\mu\,\ell_{\text{con}}$$

  với $\mathrm{sim}$ là độ tương đồng cosine. *Đọc là:* kéo gần $z_{\text{glob}}$ (mẫu dương), đẩy xa $z_{\text{prev}}$ (mẫu âm).
- **Cài đặt:** `MoonHooks`; vòng đầu chưa có mô hình vòng trước nên không có số hạng phụ; mô hình vòng trước được client giữ qua các vòng.

## C5. SCAFFOLD-BN — cải tiến do nhóm đề xuất

- **Để làm gì:** thử gộp hai ý, **SCAFFOLD (sửa hướng) + FedBN (BN ở lại client)**, xem có hơn từng ý riêng lẻ không.
- **Cách làm** (`A1A2_SPEC.md`): mọi client giữ BN riêng như FedBN; SCAFFOLD (phiên bản II) chỉ áp trên tham số học được **không phải BN**.
- **Chỉ số chấm:** $\mathrm{CDR}$ ở vòng 40 trên mô hình cá nhân hoá (E7), 3 hạt giống.

## C6. Luật cổng thắng, ghi trước khi chạy

- **Để làm gì:** tránh chọn kết quả đẹp **sau khi** đã thấy số. Điều kiện thắng được ghi trước; kết quả báo cả khi thua.
- **Phạm vi:** 4 thuật toán (FedProx, FedBN, SCAFFOLD, MOON) × 2 mức $\alpha$ ($0.1$ và $0.5$) = **8 phép so với FedAvg**, trên **5 hạt giống** (42 đến 46).
- **Một phép so chỉ "thắng" khi đủ cả ba** (`S5_SPEC.md`):
  1. **Có ý nghĩa thống kê:** $p_{\text{Holm}}\le0.05$. Với hiệu số macro-F1 từng hạt giống $d_s=M_s(\text{thuật toán})-M_s(\text{FedAvg})$, $s=1..n$ ($n=5$):

$$t=\frac{\bar d}{s_d/\sqrt n},\qquad \text{bậc tự do }n-1,\qquad p=\Pr[T_{n-1}>t]\ \text{(một phía, }H_1:\bar d>0)$$

  2. **Đủ lớn:** $\bar d\ge0.02$ (2 điểm phần trăm macro-F1).
  3. **Không đánh đổi ảnh ngoài đồng:** độ chính xác phần PlantDoc trung bình không giảm quá $0.02$.
- **Hiệu chỉnh Holm** cho 8 phép: sắp $p_{(1)}\le\dots\le p_{(8)}$, giá trị đã chỉnh $\tilde p_{(i)}=\max_{j\le i}\min\big(1,(8-j+1)\,p_{(j)}\big)$. Họ phép so cố định 8; phép lỗi vẫn ở trong họ với $p=1$.
- **Kết quả:** **0/8** phép so qua cổng; SCAFFOLD-BN (3 hạt giống) **0/4**. Nguồn: `results/noniid_deploy_select_20261109.json` ghi "S5: 0/8 WINNER5", "A1: 0/4".
- **Mô hình trên web chọn theo nhánh (b):** nhãn trong tệp là *"deployment choice by validation; NOT shown to beat FedAvg with statistical significance"*. Tức SCAFFOLD là lựa chọn triển khai theo tập kiểm định, **chưa** chứng minh thắng FedAvg.
- **Hiện ở:** 3.3, 5.3 (nhắc lại).

---

# PHẦN D — CÁCH ĐÁNH GIÁ (Chương 3 mục 3.5, Chương 4)

## D1. Top-1, Macro-F1, đúng loại cây

- **Để làm gì:** hai cách chấm bổ sung nhau vì số ảnh mỗi nhóm chênh nhau rất lớn.

$$\text{Top-1}=\frac1N\sum_i\mathbb 1[\hat y_i=y_i]\qquad F1_c=\frac{2P_cR_c}{P_c+R_c}\qquad \text{Macro-F1}=\frac1{\lvert C_s\rvert}\sum_{c\in C_s}F1_c$$

  *Đọc là:* Top-1 là tỉ lệ đoán đúng nhóm; nhóm nhiều ảnh chiếm điểm nhiều. Macro-F1 chấm **từng nhóm** rồi lấy trung bình cộng, nhóm 10 ảnh hay 3.000 ảnh nặng như nhau. $P_c$ = độ chính xác (trong số ảnh đoán là $c$, bao nhiêu đúng), $R_c$ = độ phủ (trong số ảnh thật là $c$, bao nhiêu được tìm ra).
- **Cài đặt** (`src/training/metrics.py::macro_f1`): $C_s$ là các nhóm **có mặt trong nhãn thật của tập đang đo** ("supported"); nhóm vắng mặt không kéo điểm về 0. Vì PlantDoc chỉ phủ 13/38 nhóm nên điều này quan trọng.
- **Đúng loại cây:** mô hình đoán đúng loại cây dù có thể sai bệnh.
- **Tách theo nguồn ảnh:** mọi số báo cáo tách PlantVillage (ảnh phòng thí nghiệm) và PlantDoc (ngoài đồng), vì số chung bị PlantVillage chi phối.
- **Điểm chọn checkpoint** (`summarize`): trung bình Macro-F1 của các nguồn có đủ ảnh, mỗi nguồn nặng như nhau. (Gói PC v3 lấy checkpoint cuối, không chọn theo tập kiểm định.)

## D2. Khoảng tin cậy: Wilson và bootstrap theo cụm

- **Để làm gì:** một con số đơn lẻ không nói được nó dao động bao nhiêu. Khoảng tin cậy 95% cho biết khoảng hợp lý của giá trị thật.
- **Wilson** (cho tỉ lệ $\hat p$ trên $n$ ảnh, $z=1.96$), dùng cho độ chính xác ở kiểm thử cuối:

$$\frac{\hat p+\frac{z^2}{2n}\ \pm\ z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}}{1+\frac{z^2}{n}}$$

  Lưu ý: khoảng này tính với $n=440$ tại độ chính xác trung bình của nhóm nên **không gồm dao động giữa các hạt giống**.
- **Bootstrap theo cụm** (`scripts/report_statistics.py`, 2.000 lần lấy mẫu): lấy mẫu có hoàn lại **cả cụm** (PlantDoc theo cảnh chụp gốc, PlantVillage theo nhóm lá) thay vì từng ảnh, rồi lấy khoảng 2,5%–97,5% của độ chính xác. *Vì sao theo cụm:* nhiều ảnh cắt từ cùng một cảnh hay cùng một lá **không độc lập**; lấy từng ảnh sẽ cho khoảng quá hẹp.

## D3. McNemar chính xác

- **Để làm gì:** so **hai mô hình trên đúng cùng các ảnh**. Chỉ những ảnh mà hai mô hình khác nhau mới mang thông tin.
- **Công thức:** $b$ = số ảnh A đúng, B sai; $c$ = số ảnh A sai, B đúng. Nếu hai mô hình ngang nhau thì mỗi ảnh "bất đồng" có xác suất $\tfrac12$ nghiêng về A:

$$p=2\,\Pr\big[\mathrm{Bin}(b+c,\tfrac12)\le\min(b,c)\big]\quad(\text{hai phía, tối đa }1)$$

- **Giả định:** các ảnh độc lập. Ảnh cùng cảnh có thể tương quan nên web đọc kèm khoảng tin cậy bootstrap theo cụm của hiệu số.

## D4. Kiểm định t ghép cặp theo hạt giống và Holm

Dùng để so **thuật toán** (không phải so ảnh), công thức ở C6. Lý do ghép cặp: cùng hạt giống thì cùng khởi tạo và thứ tự dữ liệu nên hiệu số bớt nhiễu. Holm sửa việc so nhiều phép cùng lúc: nếu thử 8 phép với mức 0,05 thì xác suất có ít nhất một phép "thắng" do tình cờ đã cao.

## D5. Độ tin cậy của xác suất: ECE và nhiệt độ

- **Để làm gì:** mô hình báo "chắc 90%" thì có đúng khoảng 90% số lần không?
- **ECE** (`scripts/evaluate_published_models.py`, 15 khoảng đều): chia ảnh theo độ tin cậy $\max_cp_c$ vào 15 khoảng $B_m$; so độ chính xác thật và độ tin cậy trung bình trong mỗi khoảng

$$\mathrm{ECE}=\sum_{m=1}^{15}\frac{\lvert B_m\rvert}{N}\,\Big\lvert\,\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\Big\rvert$$

  ECE càng thấp càng tốt.
- **Temperature scaling:** chia logit cho nhiệt độ $T$ trước softmax, **không đổi dự đoán**, chỉ đổi mức tự tin:

$$p_c=\frac{e^{z_c/T}}{\sum_je^{z_j/T}},\qquad T^{\star}=\arg\min_T\ \mathrm{NLL}(T)=-\frac1N\sum_i\log p_{y_i}(T)$$

  $T^{\star}$ được tìm trên **tập hiệu chỉnh riêng** (tìm theo $\log T\in[\ln0.05,\ln20]$).
- **Vì sao web PC v3 báo "chưa có dữ liệu" ở 4.4:** gói này **không dùng tập hiệu chỉnh** (tập đó được giữ niêm phong), nên không có $T^{\star}$ và xác suất hiển thị là **softmax thô**; web nói rõ điều đó thay vì hiện số giả. Một ảnh có độ tin cậy cao **không có nghĩa là chắc đúng**.
- **Lỗi "tự tin sai":** ảnh đoán sai mà độ tin cậy $\ge0.9$; web đếm riêng ở phần phân tích lỗi.

## D6. Chỉ số độ trôi (client drift) — Chương 4 và đặc tả E4

Nhóm huấn luyện đo (`docs/pc_v3_ket_qua/docs/specs/E4_SPEC.md`), với $g_1$ là mô hình chung ở vòng 1 và $G$ là cập nhật gộp của vòng:

| Chỉ số | Công thức | Nghĩa |
|---|---|---|
| $D_1$ | $\lVert w_k-g_1\rVert/\lVert g_1\rVert$ | client $k$ đã đi xa mô hình chung bao nhiêu (tương đối) |
| $D_2$ | $\lVert\Delta_k\rVert$ | độ lớn bước đi của client trong một vòng |
| $D_3$ | $\cos(\Delta_k,G)=\frac{\langle\Delta_k,G\rangle}{\lVert\Delta_k\rVert\lVert G\rVert}$ | hướng đi của client có cùng hướng với hướng chung không (1 = cùng hướng) |
| $D_5$ | $\lVert w_{\text{FedAvg}}-w_{\text{Central}}\rVert/\lVert w_{\text{Central}}\rVert$ | FedAvg lệch khỏi Centralized bao nhiêu (độ phân kỳ trọng số, Zhao và cộng sự 2018) |

Web (4.1, ở gói có nhật ký huấn luyện từng vòng; gói PC v3 không có nên biểu đồ này bị giữ lại) vẽ "độ trôi của client": phần trọng số học được $\lVert w_k-w_{\text{toàn cục}}\rVert_2$, tách khỏi thống kê BatchNorm (thành phần BatchNorm chiếm phần lớn bình phương độ lớn nên số tổng không đo mức học). Đây là **quan sát**, chưa phải kết luận nhân quả.

## D7. Độ chính xác trên nhóm client có / không có ảnh — CDR

$$\mathrm{CDR}_k=\sum_{c}p_k(c)\,\mathrm{recall}_k(c),\qquad \mathrm{CDR}=\frac1K\sum_k\mathrm{CDR}_k$$

*Đọc là:* độ phủ trung bình **theo phân bố nhãn của chính client $k$** ($p_k(c)$ là tỉ lệ nhóm $c$ trong ảnh học của $k$). Dùng để chấm mô hình cá nhân hoá (FedBN, SCAFFOLD-BN): mô hình đó phục vụ đúng nơi nó học nên đo theo phân bố nơi đó. Cổng chỉ thắng khi CDR tăng mà PlantDoc không tụt quá ngưỡng; kết quả ghi trong C3, C5.

---

# PHẦN E — NÉN, LƯỢNG TỬ HOÁ, CHI PHÍ (Chương 4, mục 4.6)

## E1. Nén bản cập nhật khi gửi lên (chiều lên)

(`src/federated/compression.py`, đặc tả A2 của nhóm huấn luyện) Chỉ tensor số thực từ 2 chiều trở lên (trọng số conv, depthwise, tuyến tính) bị nén; bias, tham số và thống kê BatchNorm giữ nguyên vì chiếm rất ít dung lượng và lượng tử hoá `running_var` làm hỏng mô hình.

- **fp16:** gửi $\Delta_k$ dạng `float16` rồi dựng lại $w_k'=g+\mathrm{float}(\mathrm{half}(\Delta_k))$. Dung lượng còn **một nửa**.
- **int8 theo độ lệch, từng kênh đầu ra:** với $\Delta=w_k-g$, mỗi kênh đầu ra $j$ một hệ số tỉ lệ

$$s_j=\frac{\max_i\lvert\Delta_{j,i}\rvert}{127},\qquad q_{j,i}=\mathrm{round}\Big(\frac{\Delta_{j,i}}{s_j}\Big)\in[-127,127]$$

  Máy chủ giải mã $\hat w=g+q\,s$. Lượng tử hoá **độ lệch** (số nhỏ, phân bố hẹp) chính xác hơn lượng tử hoá trọng số thô.
- **Số đo đã có** (gói v4b cũ, `docs/GD4_NEN_LUONG_TU_HOA_2026-10-26.md`; trên web PC v3 phần này bị giữ lại vì cần tập kiểm thử): dung lượng gửi 6,28 MB → fp16 3,19 MB (50,9%) → int8 độ lệch từng kênh 1,69 MB (27,0%), top-1 chung 97,71% so với 97,69% của fp32. Chỉ nén chiều lên; chiều xuống gửi nguyên.

## E2. Lượng tử hoá int8 động của mô hình suy luận

- **Để làm gì:** thu nhỏ tệp mô hình chạy trên máy người dùng. Bốn mô hình có bản `int8` trên web (Centralized AdamW, SGD, FedAvg, SCAFFOLD).
- **Cách làm:** `torch.ao.quantization.quantize_dynamic` với **chỉ lớp `nn.Linear`** (hai lớp của `classifier`), không cần tập hiệu chỉnh. Trọng số được lượng tử hoá đối xứng

$$q=\mathrm{round}\Big(\frac{x}{s}\Big),\ s=\frac{\max\lvert x\rvert}{127}$$

  còn **kích hoạt được lượng tử hoá ngay lúc chạy**, thang tính từ chính dữ liệu đang vào. Vì thang tính theo cả lô nên số đo phải lấy **từng ảnh một** để khớp cách web suy luận.
- **Số đo của gói PC v3** (`KET_QUA_TONG_HOP_PC.md`, E5): tệp TorchScript **4,36 so với 6,24 MB (−30%)**, Macro-F1 trên validation đổi $\le0.0015$, độ trễ CPU tương đương (nên **không** gọi là nhanh hơn), $\lvert\Delta\text{accuracy}\rvert\le0.006$ trên mọi tập.
- **Vì sao không lượng tử hoá mọi lớp:** lượng tử hoá **tĩnh** mọi lớp làm Macro-F1 sụp xuống $0.03$–$0.06$ (nhóm huấn luyện) nên không đưa lên web; đo trên gói v4b cũng cho thấy int8 mọi lớp còn khoảng 13% top-1 chung. Hai lớp `Linear` là phần lượng tử hoá được an toàn.
- **Nhãn bắt buộc trên web:** "int8 động, chỉ lớp Linear (classifier); các lớp conv vẫn fp32".

---

# PHẦN F — TOÀN VẸN, AN NINH, RIÊNG TƯ

## F1. SHA-256 trên trọng số

- **Để làm gì:** chứng minh trọng số truyền qua mạng **không bị sửa dù một byte**.
- **Cách tính** (`compute_model_hash`): băm theo thứ tự khoá đã sắp, với mỗi khoá nối **tên khoá rồi các byte của tensor**:

$$H=\mathrm{SHA256}\big(k_1\,\Vert\,\mathrm{bytes}(w_{k_1})\,\Vert\,k_2\,\Vert\,\mathrm{bytes}(w_{k_2})\cdots\big)$$

- **Giao thức hai chiều:** mỗi bên **tự băm** tệp trọng số nó gửi, kèm mã lên/xuống; bên nhận **băm lại** tệp vừa nhận rồi so chuỗi. Trùng từng ký tự thì toàn vẹn. Khác thì loại cập nhật (nhật ký `upload_hash_mismatch`, đã có lần thử cố ý sửa ngày 04-11: `artifacts/network_tamper_check`).
- **Số đã đo** (`docs/KIEM_CHUNG_PHAN_TAN_TAP_TRUNG.md`): **2.400 lượt** băm hai chiều trên 6 run Flower (mỗi run 40 vòng × 5 client, 400 lượt) **đều đạt**; bất kỳ lệch nào làm run dừng. Sai lệch gộp lớn nhất của từng run nằm trong khoảng $2.98\times10^{-8}$ đến $2.38\times10^{-7}$ (mức làm tròn số thực 32 bit, không phải sai lệch do truyền).
- **Cùng nguyên tắc** áp cho registry mô hình: web chỉ hiện số khi checkpoint và manifest khớp SHA-256 (**fail-closed**: thiếu hay sai thì ẩn, không có số dự phòng).

## F2. Máy chủ không tin số client tự báo

(`src/federated/update_validator.py`) Máy chủ **tự tính lại** từ payload nhận được: hash của mô hình cha khớp không, mọi giá trị hữu hạn không, cấu trúc (khoá, hình dạng, kiểu) đúng không, và chuẩn của cập nhật

$$\lVert\Delta_k\rVert_2=\Big\|W_{\text{client}}-W_{\text{parent}}\Big\|_2$$

Dùng để phát hiện cập nhật bất thường. Đồ án **chưa** có thí nghiệm đo độ chính xác dưới client lỗi hay bị tấn công (ghi ở hạn chế, Chương 5).

## F3. Cắt chuẩn và differential privacy mức client

(`src/federated/privacy.py`, DP-FedAvg của McMahan và cộng sự, ICLR 2018)

$$\Delta_k\leftarrow\Delta_k\cdot\min\Big(1,\frac{C}{\lVert\Delta_k\rVert_2}\Big),\qquad w_{t+1}=\sum_kp_k(w_t+\Delta_k)+\mathcal N\big(0,\sigma^2I\big),\ \ \sigma=z\,C\max_k\frac{n_k}{n}$$

- *Đọc là:* cắt để không client nào đi quá xa $C$; sau khi gộp cộng thêm nhiễu Gaussian có độ lệch chuẩn tỉ lệ $z$ (hệ số nhiễu). Ước tính $\varepsilon$ bằng RDP: $\mathrm{RDP}(\alpha)=\frac{R\alpha}{2z^2}$ cho $R$ vòng, rồi $\varepsilon=\min_\alpha\big[\mathrm{RDP}(\alpha)+\frac{\ln(1/\delta)}{\alpha-1}\big]$.
- **Giới hạn phải nói:** bảo vệ ở **cấp client** (có hay không cả một cơ sở), không phải cấp từng ảnh; máy chủ vẫn thấy từng cập nhật; thống kê BatchNorm vẫn gộp không nhiễu (thêm nhiễu làm phương sai âm); với 5 client và ~1,56 triệu tham số, nhiễu gấp hàng trăm lần $C$ ngay cả khi $z=1$ nên $\varepsilon$ nhỏ gần như chắc chắn phá mô hình (`artifacts/dp_noise_sensitivity.json`).
- **Trên web:** chỉ là tuỳ chọn **tắt mặc định** ở phần Cộng đồng (`dp_enabled`, $C=1.0$, $z=0.1$). Dự án **chưa có secure aggregation**; học liên kết **không bảo đảm riêng tư tuyệt đối** (trọng số vẫn có thể bị tấn công suy luận thành viên hay tái tạo ảnh).

---

# PHẦN G — CÁC TRANG DEMO

## G1. Demo "Chẩn đoán ảnh" (`#chan-doan`)

**Để làm gì:** thấy các mô hình trả lời ra sao trên **một ảnh cụ thể**, và hiểu vì sao có mô hình sai.

**Luồng suy luận** (cho mỗi mô hình của gói): ảnh → `canonical_v1` (A2) → logit $z$ → softmax $p$ → xếp hạng nhóm; hiện nhóm đoán, xác suất, và dấu ✓/✕ **nếu người dùng chọn nhãn thật**. Cờ "không chắc" hiện khi xác suất cao nhất dưới 50% **hoặc** hai nhóm đầu quá sát nhau. Xác suất là **softmax thô** (D5).

**Ba cách nhận diện ngang hàng** (mỗi cách một tab):
1. **Local only:** năm mô hình học riêng chạy cùng ảnh. Mô hình nào không có ảnh nhóm đó lúc học thì sai chắc chắn (B3); web chỉ ra client nào có 0 ảnh của nhóm.
2. **PlantVillage (ngoài):** một mô hình MobileNetV2 **do bên thứ ba huấn luyện** (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`), đồ án chỉ đánh giá lại, không huấn luyện lại. Tiền xử lý đúng cấu hình của tác giả (resize 256, cắt giữa 224, chuẩn hoá mean = std = 0,5); dùng chuẩn hoá ImageNet thì độ chính xác trên validation tụt từ 91,6% xuống 51,4% (`web/plantvillage_reference.py`). Là một **mốc so sánh**, không phải mô hình của đồ án. Mục 4.5.2 của Chương 4 hiện trống vì cần tập kiểm thử.
3. **Cộng đồng:** mô hình do người tham gia học tiếp (G2), phiên bản mới nhất đã qua cổng.

**Nút "Tổng hợp các mô hình":** bảng toàn bộ mô hình của gói (Centralized AdamW và SGD, FedAvg, SCAFFOLD, năm Local-only, bốn bản int8). SCAFFOLD là kết quả chính (C2).

**Grad-CAM** (`web/services/explain_service.py`) — tô vùng ảnh mô hình dựa vào để chọn một nhóm. Lấy đầu ra $A^k$ của lớp `features[-1]` (576 kênh × 7×7) và logit $y^c$ của nhóm $c$:

$$\alpha_k^c=\frac1{7\cdot7}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c=\mathrm{ReLU}\Big(\sum_k\alpha_k^c\,A^k\Big)$$

*Đọc là:* kênh nào làm logit nhóm $c$ tăng nhiều khi nó sáng lên thì được trọng số lớn; cộng các kênh có trọng số, chỉ giữ phần dương, chuẩn hoá về $[0,1]$, phóng lên 224×224 rồi phủ màu (xanh → vàng → đỏ). Cài bằng `torch.autograd.grad` mà **không gắn hook** lên mô hình dùng chung giữa các luồng.
- **Phải nói:** đây là **gợi ý trực quan, không phải bằng chứng nhân quả**; độ phân giải gốc chỉ 7×7.

## G2. Demo "Cộng đồng tham gia" (`#hoc-lien-ket`)

**Để làm gì:** để **người thật** làm client: huấn luyện ngay trong trình duyệt trên ảnh của mình, ảnh **không rời máy**, chỉ gửi trọng số một lớp. Chi tiết vận hành: `docs/COMMUNITY_FL.md`.

**Ý tưởng "học lớp cuối trên đặc trưng đóng băng":**
- Backbone và hai lớp `classifier[0..1]` của FedAvg PC v3 **đóng băng**, chạy trong trình duyệt bằng onnxruntime-web, cho vector đặc trưng $z\in\mathbb R^{1024}$ của ảnh.
- Chỉ lớp `classifier[3]` ($W\in\mathbb R^{38\times1024}$, $b\in\mathbb R^{38}$; 38.950 tham số, 155.800 byte) được huấn luyện, bằng **hồi quy softmax** viết thuần JS trong Web Worker:

$$p=\mathrm{softmax}(Wz+b),\qquad \nabla_W=\frac1m\sum_{i}(p_i-y_i)\,z_i^{\top},\quad \nabla_b=\frac1m\sum_i(p_i-y_i),\qquad W\leftarrow W-\eta\nabla_W$$

  Mini-batch SGD, xáo mỗi epoch, hạt giống cố định. Cấu hình client khuyến nghị (mặc định của mã, quản trị đổi được): 3 epoch, $\eta=0.01$, batch 16, dành 20% ảnh làm tập giữ lại.
- Vì sao chỉ lớp cuối: tính toán nhẹ để chạy trong trình duyệt; gửi 156 KB thay vì cả mô hình. Đây là *federated fine-tuning lớp cuối*, **không** phải huấn luyện lại cả mạng.

**Vòng ở máy chủ** (`src/federated/community.py`): đủ $k_{\text{target}}$ cập nhật hợp lệ (mặc định 3) thì gộp; hết hạn mà có $\ge k_{\min}=2$ thì vẫn gộp. Mỗi mã tham gia gửi tối đa một cập nhật mỗi vòng. Mỗi cập nhật được kiểm và xử lý:

1. Kiểm cấu trúc: đúng 155.800 byte, hữu hạn, hash head cha khớp (F2).
2. Số ảnh $n_k\ge n_{\min}=5$; trọng số gộp bị chặn $\tilde n_k=\min(n_k,200)$ để một người không áp đảo.
3. **Cắt chuẩn** độ dời ở $C=1.0$: $\Delta_k\leftarrow\Delta_k\min(1,C/\lVert\Delta_k\rVert)$. Cập nhật không đổi gì bị từ chối.
4. **Gộp FedAvg** theo $\tilde n_k$.
5. **Cổng chấp nhận:** máy chủ không có ảnh, nên đã trích sẵn đặc trưng của toàn bộ ảnh validation bằng đúng tệp ONNX của trình duyệt; chấm một head chỉ là một phép nhân ma trận. Head ứng viên bị **từ chối** nếu độ chính xác tổng giảm quá $\epsilon=0.005$, macro-recall giảm quá $0.005$, hoặc độ chính xác PlantDoc giảm quá $0.02$ (so với head cha). Thêm **ngân sách tích luỹ** để nhiều vòng nhỏ không trôi dần xuống: không thấp hơn mức tốt nhất từng đạt quá $0.01$ (macro-recall $0.01$, PlantDoc $0.03$).
6. Mỗi vòng gộp tạo một phiên bản head mới, lưu theo SHA-256; hệ thống khởi động lại vẫn giữ đúng vòng.

**Giới hạn phải nói:** nhãn do người dùng tự gán (chưa có chuyên gia kiểm); tập giám sát đã dùng để chọn mô hình gốc (sai số chuẩn khoảng 0,44 điểm) nên cổng chỉ chặn *tụt* chứ không chứng minh *tốt lên*; mức tăng đo được ở thí nghiệm mô phỏng chỉ khiêm tốn; vòng ít người mà mỗi người chỉ có một nhóm bệnh thì dễ bị cổng từ chối.

## G3. Demo "Đo qua mạng" (`#flower`) và Phụ lục D

**Để làm gì:** chứng minh học liên kết **chạy thật qua mạng**, không phải chỉ mô phỏng trong một tiến trình, và đo cái gì đã đi qua mạng. **Không đo độ chính xác ở đây**: máy chủ demo không có ảnh nên client học trên ảnh nhiễu, độ chính xác $\approx1/38$ là đúng kỳ vọng.

**Flower** là khung mã nguồn mở điều phối học liên kết (máy chủ + client giao tiếp qua gRPC). Trong đồ án (`src/federated/server_app.py`, `client_app.py`):
- Máy chủ khởi tạo mô hình toàn cục → phát trọng số → nhận cập nhật → **kiểm SHA-256** (F1) → gộp FedAvg theo $n_k$ → đánh giá → lưu checkpoint → ghi telemetry.
- Hai chế độ: **network deployment** (máy chủ nghe `IP:cổng`, các client là tiến trình độc lập; web dùng 5 client, `0.0.0.0:8089`) và **simulation** (client mô phỏng trong một tiến trình, dùng cho thử nhanh và quét).
- Ngoài bản mô phỏng, đã chạy **Flower độc lập** (một SuperLink, mỗi client một SuperNode) trên 2 máy tính xách tay qua mạng cục bộ — quy mô minh hoạ.

**Đo mạng tách khỏi Flower** (`src/federated/network_probe.py`): một cổng TCP riêng (cổng Flower + 1) đo **thời gian bắt tay, độ trễ khứ hồi (RTT) không tính bắt tay, và thông lượng từng chiều**, tính hoàn toàn bằng đồng hồ của client nên hai máy không cần đồng bộ giờ. Tách riêng để số đo mạng không bị lẫn với thời gian học hay truyền mô hình.

**Kiểm chứng tương đương:** FedAvg 40 vòng chạy qua Flower **khớp từng bit** với bản tự cài ở 3/3 hạt giống (cổng `flower_exact` của nhóm huấn luyện). Bốn thuật toán chịu non-IID mới kiểm ở 5 vòng đầu, một mức $\alpha$, một hạt giống.

**Lưu ý khi trình bày:** "đã chạy thành công" và "đang có tiến trình chạy" là hai trạng thái khác nhau; byte truyền trong báo cáo được đếm trong mô phỏng, không đo trên mạng thật.

---

# PHẦN H — PHỤ LỤC

## H1. Đã cài trong mã nhưng không nằm trong so sánh cuối

| Thuật toán | Công thức | Ghi chú |
|---|---|---|
| FedAvgM (Hsu và cộng sự, 2019) | $v\leftarrow\beta v+(w_{\text{gộp}}-w);\ w\leftarrow w+\eta_sv$ | động lượng phía máy chủ; $\beta=0,\eta_s=1$ cho đúng FedAvg |
| FedBNProx | FedBN cộng số hạng của FedProx | không chạy trong đợt cuối |

## H2. Cổng từ chối ảnh không phải lá (đã đo, chưa đưa lên web)

`docs/CONG_TU_CHOI_ANH_KHONG_PHAI_LA.md`: mô hình luôn trả một tên bệnh kể cả khi ảnh là xe hay phong cảnh. Đã đo 4 cổng từ chối; chỉ cổng **độ tương tự cosine của 5 láng giềng gần nhất trong thư viện đặc trưng DINOv2-small** đạt chỉ tiêu đặt trước (nhận $\ge95\%$ ảnh lá và loại $\ge90\%$ ảnh không phải lá): nhận 95,5% ảnh lá, loại 93,0% ảnh `general`. Các cổng dựa trên xác suất lớn nhất của chính mô hình (MSP) chỉ loại 7,6–8,4%. **Chưa có cổng nào được đưa vào web.**

## H3. Bảng "tên phương pháp → tệp mã"

| Phương pháp | Tệp |
|---|---|
| Mô hình, hash trọng số | `src/model/mobilenetv3.py` |
| Chia Dirichlet, đo mức lệch | `src/data/dirichlet_split.py`, `src/data/metrics.py` |
| Vòng học, mất mát, bộ tối ưu | `src/training/loop.py`, `src/centralized/train.py` |
| FedAvg (gộp) | `src/federated/strategy.py` |
| FedProx, SCAFFOLD, FedBN, MOON, FedAvgM | `src/federated/algorithms.py` |
| Flower: máy chủ, client, đo mạng | `src/federated/server_app.py`, `client_app.py`, `network_probe.py` |
| Nén khi truyền | `src/federated/compression.py` |
| Kiểm cập nhật, DP | `src/federated/update_validator.py`, `src/federated/privacy.py` |
| Học lớp cuối trong trình duyệt | `src/federated/community.py`, `web/static/js/core/community-math.js` |
| Grad-CAM | `web/services/explain_service.py` |
| ECE, nhiệt độ | `scripts/evaluate_published_models.py` |
| Bootstrap, McNemar | `scripts/report_statistics.py` |
| Luật cổng thắng, thống kê thuật toán | `docs/pc_v3_ket_qua/docs/specs/S5_SPEC.md` |

## H4. Mười câu "vì sao" hay bị hỏi

| Câu hỏi | Trả lời ngắn (xem phần) |
|---|---|
| FedAvg gộp thế nào? | Trung bình trọng số theo số ảnh, $w_{t+1}=\sum p_kw_k$ (B2) |
| Vì sao dữ liệu lệch thì FedAvg kém? | Nhiều bước cục bộ làm $w_k$ trôi về nghiệm riêng; trung bình các nghiệm riêng $\ne$ nghiệm chung (B2) |
| Vì sao Local-only nhận 0% nhóm vắng? | Gradient của logit nhóm vắng luôn đẩy xuống (B3) |
| $\alpha$ nghĩa là gì? | Độ tập trung của Dirichlet: $\alpha$ nhỏ thì mỗi nhóm bệnh dồn vào ít client (A4) |
| Top-1 khác Macro-F1 ở đâu? | Top-1 nhiều ảnh thì nặng; Macro-F1 mỗi nhóm nặng như nhau (D1) |
| Vì sao SCAFFOLD chạy trên web mà "0/8"? | Chọn theo tập kiểm định, chưa chứng minh thắng FedAvg (C2, C6) |
| 0/8 là gì? | Số phép so thuật toán qua cổng thắng ghi trước, không phải điểm thi (C6) |
| Vì sao xác suất không hiệu chuẩn? | Gói không dùng tập hiệu chỉnh niêm phong nên không có $T^{\star}$ (D5) |
| int8 nhanh hơn à? | Không, tệp nhỏ hơn 30%, độ trễ tương đương (E2) |
| Ảnh có rời máy không? | Không. Chỉ trọng số (FedAvg) hoặc trọng số một lớp (Cộng đồng) đi qua mạng, kèm mã băm (B2, F1, G2) |
