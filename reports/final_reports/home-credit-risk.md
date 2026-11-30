# Dàn ý slides — Dự đoán rủi ro tín dụng trên Home Credit Default Risk

**Tổng: 28 slides.** Gồm 4 slide mở đầu, 5 slide EDA, 4 slide tiền xử lý, 5 slide xây dựng đặc trưng (FE), 8 slide training/tuning và 2 slide kết thúc.

**Quy ước:**
- Mọi bảng số liệu chỉ có cột **ROC-AUC** (trung bình), không có std.
- Ảnh `images/...` lấy từ `home-credit-risk_v2.0/LaTex/BTL P4AIDS - HK261/images/`.
- "Vẽ lại" nghĩa là dựng lại biểu đồ bằng React/SVG từ số liệu trong báo cáo, cho đồng bộ với theme của slide.

---

## PHẦN 0 — Mở đầu (4 slides)

### Slide 1 — Trang bìa
- Tiêu đề: *Xây dựng và đánh giá mô hình dự đoán rủi ro tín dụng trên bộ dữ liệu Home Credit Default Risk*
- Môn CO3135 · GVHD ThS. Trần Huy · Bùi Nhật Quí (2312864), Nguyễn Tấn Phúc (2312703)
- **Hình:** logo BK (`format/HCMUT Logo.png`)

### Slide 2 — Bài toán
- Đầu vào là thông tin hồ sơ vay và lịch sử tín dụng. Đầu ra là xác suất khách hàng gặp khó khăn trả nợ.
- Đây là bài toán phân loại nhị phân, độ đo chính là **ROC-AUC** (cũng là độ đo của Kaggle).
- 3 thách thức chính:
  - dữ liệu đa bảng
  - mất cân bằng lớp
  - cần xác suất được hiệu chuẩn tốt
- **Hình:** sơ đồ đơn giản `Hồ sơ vay → Mô hình → p̂ ∈ [0,1]`

### Slide 3 — Bộ dữ liệu
- 8 bảng, khoảng **58,5 triệu dòng**, 2,5 GiB.
- 307.511 hồ sơ có nhãn, tỷ lệ vỡ nợ **8,07%** (cứ khoảng 11,4 hồ sơ thì có 1 hồ sơ vỡ nợ).
- Các bảng liên kết qua 3 khóa `SK_ID_CURR`, `SK_ID_PREV`, `SK_ID_BUREAU`, đều theo quan hệ 1–nhiều.
- **Hình:** `images/home_credit_schema.jpg` (Hình 1)

### Slide 4 — Pipeline tổng quan / Agenda
- **Sơ đồ ngang 4 khối:** EDA → Tiền xử lý → Feature Engineering → Training & Tuning (E1–E6)
- Dưới mỗi khối là 1 con số nổi bật:
  - Parquet giảm 73% dung lượng
  - 3,27 triệu ô được chuẩn hóa thành giá trị khuyết
  - 180 biến
  - ROC-AUC 0,788
- Slide này dùng lại làm "divider" cho từng phần (tô sáng khối tương ứng).

---

## PHẦN I — EDA (5 slides)

### Slide 5 — Chuyển CSV → Parquet
- Đọc và ghi theo khối 16 MiB, nén Snappy, giữ nguyên giá trị gốc.
- 2 KPI lớn:
  - dung lượng **2.559 MiB → 687 MiB (−73%)**
  - thời gian đọc **51,6 s → 3,7 s (13,9×)**
- **Hình:** `images/nb01-5.png` (biểu đồ dung lượng và thời gian đọc)

### Slide 6 — Chất lượng dữ liệu: giá trị khuyết
- `application_train` có 22,4% ô bị khuyết. Chỉ **3,69%** hồ sơ có đầy đủ mọi trường, nên không thể bỏ dòng.
- Một số cột khuyết nặng:
  - các cột mô tả tòa nhà khuyết khoảng 69%
  - `RATE_INTEREST_*` khuyết 99,6%
  - `AMT_ANNUITY` (bureau) khuyết 71,5%
- **Bảng (rút gọn từ Bảng 9):** Bảng | Tỷ lệ ô khuyết (%), gồm 8 dòng
- Ghi chú: các mã đặc biệt như `XNA`, `365243` chưa được tính, nên mức khuyết thực tế còn cao hơn.

### Slide 7 — Khóa và tính toàn vẹn tham chiếu
- 7/8 bảng có khóa định danh hợp lệ. `installments_payments` không có khóa tự nhiên.
- Cả 5 quan hệ qua `SK_ID_CURR` đều toàn vẹn. 4 quan hệ qua `SK_ID_PREV`/`SK_ID_BUREAU` có bản ghi mồ côi.
- **Bảng (Bảng 11 rút gọn):** Bảng con | Khóa ngoại | Tỷ lệ mồ côi (%)
  - bureau_balance 11,4
  - POS 3,4
  - installments 9,2
  - credit_card 28,2
- **Thông điệp:** nếu inner join thì mất 3–28% lịch sử. Vì vậy nhóm tổng hợp lịch sử trực tiếp theo `SK_ID_CURR`.

### Slide 8 — Cố định phân chia dữ liệu
- Hold-out 20% (61.503 hồ sơ, seed 2026). Phần development 80% (246.008 hồ sơ) chia 5-fold stratified (seed 42).
- Phân chia được cố định **trước** khi làm sạch và FE, có mã băm SHA-256 kèm theo. Nhãn hold-out chỉ được đọc 1 lần.
- **Hình:** sơ đồ chia 307.511 → 246.008 (5 fold) + 61.503 (hold-out), kèm `images/nb01-2.png` (tỷ lệ dương mỗi fold ≈ 8,07%)

### Slide 9 — Tổng kết EDA → định hướng
- 5 gạch đầu dòng, mỗi dòng dạng "phát hiện → hành động":
  - khuyết nhiều → xử lý theo từng thuộc tính
  - bản ghi mồ côi → tổng hợp theo `SK_ID_CURR`
  - installments không có khóa → tách cấp lần thanh toán và cấp kỳ trả góp
  - test có 11 cột hằng → dấu hiệu lệch phân phối
  - split được cố định
- **Hình:** không có, dùng layout 2 cột "Phát hiện | Hành động".

---

## PHẦN II — Tiền xử lý (4 slides)

### Slide 10 — Nguyên tắc làm sạch
- 3 nguyên tắc, mỗi nguyên tắc 1 card:
  1. Quy tắc cố định theo ý nghĩa cột, không học từ dữ liệu, nên không rò rỉ.
  2. Chỉ sửa khi có căn cứ rõ ràng; không cắt ngoại lai, không đổi dấu cột ngày.
  3. Bảo toàn cấu trúc: số dòng, khóa và `TARGET` không đổi.
- Lưu ý: bước này **không** điền khuyết, mã hóa hay chuẩn hóa. Các việc đó được để lại cho từng fold lúc train.

### Slide 11 — Quy tắc làm sạch và kết quả
- **Bảng (Bảng 12):** Quy tắc | Phạm vi | Số ô
  - chuỗi rỗng → NaN: 1,70 triệu
  - `365243` → NaN (DAYS_EMPLOYED): 64.648
  - `365243` → NaN (previous_application): 1,51 triệu
  - `XNA` → NaN (CODE_GENDER): 4
  - **Tổng: 3,27 triệu ô**
- Giải thích ngắn: `365243` ngày ≈ 1.000 năm, nên đây là mã quy ước chứ không phải số ngày thật.
- **Hình:** `images/nb02-3.png` (top 15 cột có nhiều ô bị chuyển thành giá trị khuyết)

### Slide 12 — Những gì được giữ nguyên
- `XNA`/`XAP` ở các cột khác được giữ làm một hạng mục riêng: "không áp dụng" khác với "không rõ".
- Số tiền âm (credit card 2,85%, bureau 8.418 dòng) được giữ nguyên vì có thể là khoản trả thừa hoặc điều chỉnh.
- Bản ghi mồ côi được giữ lại. Riêng `bureau_balance` mồ côi (3,12 triệu dòng) không gán được cho khách hàng nào.
- **Hình:** không có, dùng 3 card icon.

### Slide 13 — Kỳ trả góp ≠ lần thanh toán
- 13,6 triệu dòng tương ứng 12,95 triệu kỳ, trong đó có 640.905 kỳ trải trên nhiều dòng.
- **Ví dụ minh họa (vẽ lại thành sơ đồ):**
  - Kỳ phải trả 3.229,065, được trả qua 2 giao dịch 3.212,865 + 16,200, tức là trả đủ **100%**.
  - Nếu cộng theo từng dòng: tỷ lệ chỉ còn 50%.
  - Nếu xóa dòng "trùng": tỷ lệ là 99,5% và kỳ này bị xem là trả thiếu.
- Kết luận: số tiền thực trả được cộng theo giao dịch trong kỳ, còn số tiền phải trả chỉ tính 1 lần.

---

## PHẦN III — Feature Engineering (5 slides)

### Slide 14 — Nguyên tắc tổng hợp
- **Hình (vẽ lại):** sơ đồ tổng hợp phân cấp `tháng → khoản tín dụng → hồ sơ vay` (riêng installments thêm cấp `lần thanh toán → kỳ`)
- 4 nguyên tắc:
  - tổng hợp theo từng cấp
  - không dùng nhãn và không học từ dữ liệu
  - giữ nguyên ý nghĩa giá trị khuyết (tổng của toàn NaN vẫn là NaN, không phải 0)
  - chỉ dùng bản ghi có mốc thời gian ≤ 0

### Slide 15 — 10 đặc trưng từ hồ sơ hiện tại
- **Bảng (Bảng 15, rút gọn):** Đặc trưng | Cách xác định
  - CREDIT/INCOME
  - ANNUITY/INCOME
  - CREDIT/ANNUITY
  - CREDIT/GOODS
  - INCOME/FAMILY
  - AGE_YEARS
  - EMPLOYMENT_YEARS
  - EMPLOYMENT/AGE
  - EXT_SOURCE_MEAN
  - EXT_SOURCE_STD
- Callout: nhóm này đóng góp nhiều nhất trong E2 (+0,00635 ROC-AUC, khoảng 26% tổng mức tăng). Mục này có thể chuyển xuống slide 22 làm "foreshadow".

### Slide 16 — Đặc trưng lịch sử: Bureau, Previous, POS, Credit card
- 4 cột, mỗi cột ghi số biến và 2–3 biến tiêu biểu:
  - **Bureau (17):** số khoản, tỷ lệ đang hoạt động, dư nợ, quá hạn lớn nhất, tỷ lệ tháng quá hạn
  - **Previous (10):** số hồ sơ, tỷ lệ duyệt/từ chối, tỷ số cấp/đề nghị, số hồ sơ trong 365 ngày
  - **POS (6):** quá hạn lớn nhất, số kỳ còn lại
  - **Credit card (8):** mức sử dụng hạn mức, dư nợ gần nhất
- **Hộp nhỏ, công thức r_khoản vs r_tháng.** Ví dụ: (50% + 10%)/2 = 30% so với 2/12 ≈ 16,7%.

### Slide 17 — Đặc trưng hành vi trả góp
- Công thức r_k = Σ P_ki / A_k. Kỳ được coi là trả thiếu khi r_k < 1. Độ trễ = ngày trả cuối − ngày đến hạn, chặn dưới tại 0.
- 9 biến, ví dụ:
  - số kỳ đến hạn
  - tỷ lệ thực trả trung bình
  - độ trễ lớn nhất
  - tỷ lệ kỳ trả thiếu
- Điểm nhấn: biến đếm đi kèm tỷ lệ. Trả thiếu 50% từ 2 kỳ khác với từ 20 kỳ.

### Slide 18 — Ghép dữ liệu và bộ dữ liệu cuối
- Left join 1–1 theo `SK_ID_CURR` và thêm cờ `HAS_*`: "không có lịch sử" khác với "có lịch sử nhưng bằng 0".
- **Hình:** `images/nb03-7.png` (độ phủ lịch sử từng nguồn; thẻ tín dụng chỉ 28,3%)
- **Khối số liệu cuối:** 120 gốc + 10 từ hồ sơ + 50 lịch sử = **180 biến** (164 số, 16 phân loại)
- 3 tập dữ liệu:
  - Development 246.008
  - Hold-out 61.503
  - Kaggle test 48.744

---

## PHẦN IV — Training & Tuning (8 slides)

### Slide 19 — Thiết kế thực nghiệm
- **Hình (vẽ lại):** chuỗi 6 bước E1 → E6, mỗi ô ghi quyết định được chuyển sang bước sau:
  - E1 Baseline → mốc tham chiếu
  - E2 Ablation → 180 biến
  - E3 Imbalance → `class_weight`
  - E4 Optuna → bộ siêu tham số tốt nhất
  - E5 Ensemble → OOF
  - E6 Calibration → `stacking + isotonic`
- **Giao thức (3 dòng):**
  - mọi phép fit chỉ trên phần train của fold
  - chọn mô hình bằng CV
  - hold-out chỉ đọc 1 lần
- 3 mô hình:
  - LightGBM (category native)
  - XGBoost (OOF target encoding)
  - CatBoost (native categorical)
- Tùy chọn: chèn nhỏ `images/level_vs_leaf_wise.png` và `images/oblivious_vs_regular_tree.jpg`.

### Slide 20 — E1 Baseline và E2 Feature ablation
- E1: LightGBM mặc định trên 120 biến gốc đạt ROC-AUC **0,7542**. Top gain là EXT_SOURCE_3, EXT_SOURCE_2, ORGANIZATION_TYPE.
- **Biểu đồ (vẽ lại, bar/step chart), ROC-AUC cộng dồn theo nhóm biến:**

| Tập biến | Số biến | ROC-AUC |
|---|---|---|
| main | 120 | 0,7542 |
| + ratios | 130 | 0,7606 |
| + bureau | 147 | 0,7651 |
| + previous | 157 | 0,7682 |
| + POS | 163 | 0,7720 |
| + credit card | 171 | 0,7759 |
| + installments | 180 | **0,7784** |

- **Thông điệp:** mọi nhóm đều làm tăng ROC-AUC, tổng cộng **+0,0241**. Nhóm tỷ số từ bảng chính tăng nhiều nhất.

### Slide 21 — E3 Xử lý mất cân bằng lớp
- **Bảng:**

| Biến thể | ROC-AUC |
|---|---|
| none | 0,7784 |
| class_weight | **0,7792** |
| undersample | 0,7775 |
| SMOTENC | 0,6912 |

- Chọn `class_weight` vì ROC-AUC cao nhất và vẫn giữ toàn bộ dữ liệu huấn luyện. Mức tăng rất nhỏ, gần như tương đương `none`.
- **Cảnh báo:** `class_weight` đẩy xác suất trung bình lên 0,38 (tỷ lệ thật là 0,08), nên **bắt buộc calibration** ở E6.
- SMOTENC giảm mạnh (−0,087), do phải điền khuyết và sinh mẫu trong không gian 180 chiều.

### Slide 22 — E4 Tuning bằng Optuna
- Optuna TPE, 40 trial mỗi mô hình, MedianPruner, tối đa 2.000 vòng kèm early stopping 100.
- **Bảng không gian tìm kiếm (rút gọn):** mỗi mô hình 1 dòng, liệt kê tên các siêu tham số chính
  - LightGBM: num_leaves, learning_rate, min_child_samples, colsample, reg_α/λ
  - XGBoost: max_depth, learning_rate, min_child_weight, subsample, colsample, reg_α/λ
  - CatBoost: depth, learning_rate, l2_leaf_reg, border_count
- **Hình:** `images/E4_optuna_history.png`. Sau khoảng 5 trial kết quả gần như hội tụ.

### Slide 23 — E4 Kết quả tuning
- **Bảng:**

| Mô hình | Mặc định | Sau tuning | ΔAUC |
|---|---|---|---|
| LightGBM | 0,7792 | **0,7842** | +0,0050 |
| XGBoost | 0,7753 | **0,7872** | +0,0119 |
| CatBoost | 0,7826 | **0,7861** | +0,0035 |

- XGBoost được lợi nhiều nhất và vượt lên dẫn đầu. Callout siêu tham số đáng chú ý: XGB max_depth=4, CatBoost depth=5 (cây nông kèm nhiều vòng lặp).

### Slide 24 — E5 Ensemble
- 2 cách kết hợp, đều cross-fitted:
  - weighted average (trọng số chọn theo log loss)
  - stacking (logistic regression làm meta-learner)
- **Bảng (trung bình 3 seed, trên OOF):**

| Mô hình | ROC-AUC |
|---|---|
| LightGBM | 0,7841 |
| XGBoost | 0,7872 |
| CatBoost | 0,7862 |
| Weighted average | 0,7841 |
| **Stacking** | **0,7878** |

- Weighted average dồn toàn bộ trọng số cho LightGBM. Stacking dùng hệ số gần đều (1,64 / 1,68 / 1,59).
- **Hình:** `images/E5_roc_pr.png` (có thể chỉ cắt nửa ROC)

### Slide 25 — E6 Calibration
- So sánh 3 phương án none / Platt / isotonic, cross-fitted trên OOF.
- **Hình chính:** `images/E6_reliability.png`. Trước calibration, đường cong lệch xa đường chéo. Sau calibration, đường bám sát đường chéo.
- Chốt **stacking + isotonic**: Brier thấp nhất trên OOF. Isotonic chỉ làm ROC-AUC giảm khoảng 0,0002.
- Theo yêu cầu "chỉ ROC-AUC" nên slide này không có bảng. Brier/ECE chỉ được nhắc trong lời nói hoặc notes.

### Slide 26 — Kiểm định trên hold-out và Kaggle
- **Bảng 1, ROC-AUC của mô hình chốt:**

| Tập đánh giá | ROC-AUC |
|---|---|
| 5-fold CV (OOF) | 0,7876 |
| Hold-out (đọc 1 lần) | 0,7881 |
| Kaggle Public | 0,7927 |
| **Kaggle Private** | **0,7862** |

- **Bảng 2, hold-out theo mô hình (xác suất chưa hiệu chuẩn):**
  - LightGBM 0,7849
  - XGBoost 0,7881
  - CatBoost 0,7869
  - Stacking 0,7882
- Kiểm định DeLong: stacking tốt hơn LightGBM và CatBoost có ý nghĩa thống kê, nhưng **không khác biệt** với XGBoost (p = 0,73).
- **Hình:** `images/kaggle_submission.jpg` (nhỏ, ở góc)

---

## Kết thúc (2 slides)

### Slide 27 — Kết luận
- 3 câu hỏi nghiên cứu (RQ), mỗi câu một card trả lời 1 dòng:
  - **RQ1:** mọi nhóm biến lịch sử đều có ích, tổng +0,024 ROC-AUC.
  - **RQ3:** `class_weight` ≈ `none` về ROC-AUC nhưng làm lệch xác suất; SMOTENC phản tác dụng; tuning giúp cả 3 mô hình, XGBoost tăng nhiều nhất.
  - **RQ2:** stacking + isotonic đạt 0,788 trên hold-out, nhưng XGBoost đơn lẻ cũng gần tương đương.
- Hướng phát triển:
  - đặc trưng theo cửa sổ thời gian
  - nested CV
  - kiểm tra fairness
  - chia dữ liệu theo thời gian

### Slide 28 — Cảm ơn / Q&A

---

## Gợi ý rút gọn thêm (nếu cần khoảng 22–24 slides)
- Gộp slide 5 vào slide 6 (Parquet chỉ còn 1 KPI nhỏ).
- Gộp slide 12 vào slide 11.
- Gộp slide 16 và 17 thành "Đặc trưng lịch sử".
- Gộp slide 22 và 23 (bỏ bảng không gian tìm kiếm, giữ bảng kết quả và hình Optuna).

## Cần xác nhận trước khi dựng slides
1. Dùng theme nào: `blue-and-white`, `risk-ledger` (đã có trong `themes/`) hay một theme mới?
2. Ngôn ngữ trên slide: tiếng Việt hoàn toàn, hay giữ thuật ngữ tiếng Anh (ROC-AUC, stacking, calibration…) như trên?
3. Có cần speaker notes (kịch bản nói) cho từng slide không?
