# Báo cáo tổng hợp: trích xuất bộ ba (target, aspect, sentiment) từ tin tài chính

Đề tài Nhóm 8 (UET-VNU). Báo cáo gom toàn bộ kết quả từ đầu đến nay (24–29/11/2026): dữ liệu, các baseline, mô hình
multi-task, các lượt tinh chỉnh và phân tích. Mọi con số lấy từ các báo cáo chi tiết trong `reports/` và từ các run
trên Kaggle (GPU T4). Code: nhánh `claude/adoring-fermat-r9ta0k` của `ptrnghieu/SEntFiN`.

## Tóm tắt

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu | 3 nguồn (SEntFiN, FiQA, FinEntity), 21.189 cặp (câu, target) trong một schema, 21 lớp aspect; công bố tại `hhieupt/sentfin-fiqa-absa` (28 config) |
| Dữ liệu tin Việt Nam | 1.679 câu, 3.623 bộ ba gán bằng LLM; 300 câu test đang chờ nhóm kiểm tra |
| Encoder tốt nhất | RoBERTa (giữ chữ hoa); hơn FinBERT 5–8 điểm ở trích xuất target |
| Kiến trúc chính | Multi-task: một encoder, BIO + CRF, đầu ra sentiment và aspect theo span, levitated markers |
| **Hệ thống tốt nhất** | **RoBERTa-large + markers, ensemble 3 seed: F1 bộ ba 0,748** (toàn bộ test), **0,843** (tập golden) |
| Hệ thống gọn cho triển khai | RoBERTa-base + markers: 0,723 (1 mô hình), 0,734 (ensemble); trên tin tức có nhãn sạch ngang bản large (~0,85–0,86) |
| Trần ước tính | Tìm span đã bão hoà (~0,93); trên tin tức có nhãn sạch mô hình ở ~0,86; phần còn lại chủ yếu do nhãn LLM và câu khó |

---

## 1. Dữ liệu

### 1.1. Nguồn và quy mô

| Nguồn | Văn bản | Cặp (câu, target) | Ghi chú |
|---|---|---|---|
| SEntFiN 1.0 | 10.679 tiêu đề | 17.183 (14.318 người gán + 2.865 LLM bổ sung) | Tin tài chính Ấn Độ, sentiment theo từng target |
| FiQA 2018 Task 1 (`TheFinAI/en-fiqa-absa`) | 1.111 (436 tiêu đề, 675 bài đăng) | 1.875 (1.173 người gán + 702 LLM bổ sung) | Điểm sentiment liên tục [−1, 1]; truy cập có điều kiện |
| FinEntity | 1.371 câu (215 câu không có target) | 2.131 target | Tin Reuters, mọi thực thể tài chính đều được gán |
| **Tổng** | | **21.189** | train / valid / test: 16.657 / 2.163 / 2.369 cặp |

**Làm sạch** (chi tiết: `reports/data_profile.md`, `reports/DATASET_COMPARISON.md`):
- SEntFiN: sửa 19 tên thực thể bị lỗi thay thế hàng loạt ("Hold" thành "neutral"), 8 tên bị cắt cụt, 13 ô nhãn sai định dạng;
  gộp 67 tiêu đề trùng, bỏ 7 nhãn mâu thuẫn; căn vị trí target theo ranh giới từ (99,5% khớp chính xác).
- FiQA: sửa lỗi mã hoá ký tự, bỏ 22 nhãn mục bị dính vào câu, sửa 14 target viết sai.
- FinEntity: tính lại vị trí span sau khi bỏ mã Reuters, tách câu bằng chính bộ tách câu của crawler.

### 1.2. Chia split
- **SEntFiN, FinEntity:** không có split chính thức; tự chia 80/10/10, gom nhóm các câu gần trùng (và câu cùng đoạn với
  FinEntity), cố định trong `splits/`.
- **FiQA:** giữ split chính thức (822 / 117 / 234 cặp gốc). Lưu ý bộ FiQA-SA của FinBen chia cùng các câu theo cách khác
  (147/230 câu test của ta nằm trong train của FiQA-SA): không trộn hai bộ.

### 1.3. Nhãn sentiment: thống nhất nghĩa giữa các nguồn
- FiQA có điểm liên tục; ngưỡng FinBen ±0,1 chỉ cho 7,8% neutral, trong khi SEntFiN có 38%.
- Hiệu chỉnh ngưỡng bằng một LLM "cầu nối" gán theo quy ước của SEntFiN (khớp 83,9% với nhãn người SEntFiN), chỉ trên
  train + valid của FiQA: **negative < −0,1 ≤ neutral < 0,22 ≤ positive**. Khoảng tin cậy của ngưỡng dương [0,18; 0,28]
  không chứa 0,1. Trên test FiQA, ngưỡng mới khớp 80,8% so với 78,2% của FinBen.
- **Soft label:** FiQA dùng Normal(điểm, σ = 0,083); SEntFiN, FinEntity làm mượt sang lớp kề với tỷ lệ 4,37% đo từ các
  tiêu đề trùng; nhãn LLM làm mượt theo độ tin cậy (7,1% / 42,7% / 66,7%).
- Bộ riêng **`fiqa_finben`** giữ ngưỡng ±0,1 để so với số liệu FinBen (không train chung: xung đột ở khoảng 0,1–0,22, nơi
  65% cặp theo quy ước SEntFiN là neutral).

### 1.4. Aspect
- Bộ 21 lớp, 5 nhóm (Corporate, Stock, Market, Economy, Other), xem `reports/ASPECT_GUIDELINES.md`.
- Gán bằng LLM (`gpt-6-luna`) cho toàn bộ 21.189 cặp, có kiểm tra target trả về để tránh lệch nhãn. 81% nhãn có độ tin
  cậy `high`, 19% `medium`/`low`.
- So với nhãn aspect gốc do người gán của FiQA: nhãn LLM khớp 84,8% (macro-F1 0,616).

### 1.5. Bổ sung target bằng LLM
SEntFiN và FiQA không gán hết target trong câu. LLM điền target còn thiếu (3.567 target trong 11.790 câu). Kiểm chứng trên
FinEntity (ẩn một nửa target gold): tìm lại 94,3% target bị ẩn; precision 88,1% trong phạm vi của FinEntity (công ty, chỉ
số, cơ quan). Sửa một lỗi bộ lọc loại nhầm tên bắt đầu bằng "the" ("the Ministry of Finance").

### 1.6. Công bố và EDA
- Hugging Face `hhieupt/sentfin-fiqa-absa`: public, có điều kiện truy cập, 28 config (pairs, sentences, file instruct cho LLM).
- EDA (`reports/eda/EDA.md`): từ vựng train gộp 3 nguồn vẫn thiếu **15,5%** từ của tin Việt Nam.

### 1.7. Tin Việt Nam (miền triển khai)
- 1.679 câu tiếng Anh từ 392 bài (vietnamnews, vneconomy, sggp; repo crawler `minhhai205/aspect-based-FSA`).
- Gán bằng LLM: 3.623 bộ ba; neutral 53%, aspect `Strategy & Operations` 26% (train chỉ 5%) → lệch miền rõ.
- Split theo bài: train 1.238 / valid 141 / test **300 câu** (65 bài). Ba file kiểm tra cho nhóm (120 câu/người, 30 câu chung).
- Đã đẩy `data/sentences_clean_labeled.json` lên repo crawler.

---

## 2. Cách đánh giá

- **Chỉ số chính:** F1 bộ ba, khớp chính xác vị trí span (`absa_models/triplets.py`). Báo kèm các mức span, span + sentiment,
  span + aspect, bộ ba với aspect mức 1, và theo từng nguồn.
- **Các tập chấm:**
  - toàn bộ test: 1.439 câu, 2.365 bộ ba;
  - bỏ FiQA: 1.209 câu (FinEntity + SEntFiN), sát miền tin tức của đề tài;
  - **golden:** 861 câu có mọi bộ ba đều do người gán target và sentiment, aspect độ tin cậy `high`.
- **Nhiễu:** chạy lại RoBERTa cùng cấu hình và seed vẫn lệch tới ~2 điểm → mọi kết luận dựa trên 3 seed; chọn cấu hình theo
  tập valid.

---

## 3. Baseline đơn task (từng bước riêng)

5 encoder, cùng công thức train, 1 seed (`reports/encoder_comparison.md`):

| Task | Chỉ số | FinBERT gốc | ProsusAI FinBERT | FinBERT-tone | **RoBERTa-base** | BiLSTM-GloVe |
|---|---|---|---|---|---|---|
| 1a | F1 tìm target (FinEntity) | 0,859 | 0,907 | 0,881 | **0,944** | 0,793 |
| 1a | + target LLM bổ sung | 0,887 | 0,924 | 0,885 | **0,970** | 0,777 |
| 1a | Span + sentiment, joint (bài báo FinEntity: 0,85) | 0,735 | 0,815 | 0,772 | **0,863** | 0,651 |
| 1b | SEntFiN macro-F1 | 0,874 | **0,894** | 0,867 | 0,893 | 0,836 |
| 1b | FinEntity macro-F1 | 0,865 | 0,907 | 0,856 | **0,934** | 0,829 |
| 1b | FiQA macro-F1 | 0,649 | 0,652 | 0,644 | **0,687** | 0,579 |
| 1c | Aspect mức 2 macro-F1 | 0,788 | 0,800 | 0,785 | **0,832** | 0,772 |

- **Chữ hoa/thường là lý do chính:** các FinBERT và GloVe chuyển về chữ thường; `bert-base-cased` (giữ chữ hoa) đạt 0,942 ở
  trích xuất so với FinBERT 0,887. Pretrain tài chính chỉ nhỉnh ở aspect.
- Bản tái hiện FinEntity: RoBERTa đạt 0,863, vượt 0,85 của bài báo.

---

## 4. Bộ ba: pipeline so với multi-task

- **Pipeline:** 3 mô hình nối tiếp (tìm target → sentiment → aspect, mô hình phân loại đọc câu có đánh dấu `<t>…</t>`).
- **Multi-task** (`absa_models/multitask.py`): một encoder, BIO + CRF, biểu diễn span [đầu; cuối; trung bình; độ dài] +
  attention ra cả câu, hai đầu ra sentiment (soft label) và aspect. Mô tả đầy đủ: `docs/multitask_model.md`.

F1 bộ ba, toàn bộ test, 1 seed (`reports/triplet_results.md`):

| Encoder | Pipeline | Multi-task |
|---|---|---|
| RoBERTa-base | 0,709 | 0,711 |
| BERT-base-cased | 0,652 | 0,672 |
| FinBERT gốc | 0,646 | 0,666 |
| BiLSTM-GloVe | 0,587 | 0,600 |

Qua 3 seed (RoBERTa-base, `reports/seed_study.md`): multi-task **0,717 ± 0,006**, pipeline 0,709 ± 0,011. Multi-task hơn ở
cả 3 seed trên FiQA (+3,3) và FinEntity span + sentiment (+2,2); trên tổng thể là ngang nhau trong mức dao động, với 1 mô hình
thay vì 3. Train 20 epoch không hơn 10 epoch.

---

## 5. Cải tiến mô hình multi-task

### 5.1. Ablation 7 cải tiến đầu ra (RoBERTa-base, 3 seed, `reports/ablation_results.md`)

| Biến thể | Bộ ba (toàn bộ) | Bộ ba (bỏ FiQA) |
|---|---|---|
| base | 0,719 ± 0,004 | 0,744 |
| **mark** (levitated markers) | **0,723 ± 0,002** | **0,750** |
| conf (trọng số theo độ tin cậy LLM) | 0,719 ± 0,004 | 0,745 |
| all (cả 5) | 0,718 ± 0,003 | 0,744 |
| hier (aspect hai tầng) | 0,717 ± 0,006 | 0,745 |
| markord (markers + sentiment có thứ tự) | 0,713 ± 0,002 | 0,740 |
| ord (sentiment có thứ tự) | 0,709 ± 0,005 | 0,735 |
| sent (vector câu cho aspect) | 0,702 ± 0,021 | 0,727 |

- Chỉ **levitated markers** giúp (span + sentiment tăng ở cả 3 seed). Đây là cấu hình được chọn.
- Sentiment có thứ tự giảm 38% lỗi nhầm positive ↔ negative nhưng tăng lỗi ở neutral → −1 điểm.

### 5.2. Quét siêu tham số (2 seed, `reports/hparam_sweep.md`)
learning rate 2e-5 / 5e-5, learning rate riêng 1e-3 cho đầu ra, λ sentiment = 2, batch 32: **không cấu hình nào vượt mặc định
trên tập valid** (0,739–0,746 so với 0,748); test nằm trong 0,718–0,727. Giữ mặc định.

### 5.3. Encoder lớn và ensemble (`reports/ensemble.md`)

| Hệ thống | Toàn bộ test | Bỏ FiQA | Golden | Golden, bỏ FiQA |
|---|---|---|---|---|
| RoBERTa-base, 1 mô hình | 0,723 ± 0,002 | 0,750 | 0,828 | 0,847 |
| RoBERTa-base, ensemble 3 seed | 0,734 | 0,760 | 0,837 | **0,857** |
| RoBERTa-large, 1 mô hình | 0,740 ± 0,008 | 0,762 | 0,835 | 0,849 |
| **RoBERTa-large, ensemble 3 seed** | **0,748** | **0,767** | **0,843** | 0,855 |
| *Pipeline RoBERTa-base, 1 mô hình (đối chứng)* | *0,709 ± 0,011* | *0,741* | *0,811* | *0,833* |
| *Pipeline RoBERTa-base, ensemble 3 seed (đối chứng)* | *0,721* | *0,751* | *0,823* | *0,844* |

- Ensemble: bỏ phiếu (giữ span ≥ 2/3 mô hình, nhãn theo đa số), cố định trước, +1–1,4 điểm ở mọi mức.
- Bản large tăng ở sentiment và aspect, chủ yếu trên FiQA và phần nhãn khó; tìm span không đổi (~0,93). Trên tin tức có nhãn
  sạch, large và base ngang nhau.

---

## 6. Phân tích trần (vì sao dừng ở 0,72–0,75)

Chi tiết: `reports/ceiling_analysis.md`, `reports/aspect_votes.md`.

1. **Ba bước nhân với nhau:** SEntFiN (target do người gán) 0,955 × 0,894 × 0,913 ≈ 0,78.
2. **Một phần nhãn gold mơ hồ hoặc do LLM tạo:** aspect độ tin cậy `medium` (19% bộ ba) chỉ khớp 63% (so với 94% ở `high`);
   21% bộ ba test có target và sentiment do LLM tạo (đúng 58% bộ ba).
3. **Chấm span chính xác:** cho phép span chồng lấn thì 0,723 → 0,748.
4. **Câu khó:** câu có target trái chiều đúng 65% bộ ba (77% ở câu thường).
5. **Tập golden:** cùng mô hình đạt 0,828 (so với 0,723 trên toàn bộ test).
6. **Bỏ phiếu lại aspect (3 lượt LLM):** nhãn `high` tự khớp 97%, nhãn không chắc chỉ 68% → mơ hồ thật. Nhãn đa số chỉ
   làm điểm nhích +0,2 đến +0,6; aspect còn tối đa ~4 điểm để khai thác (trần khớp ~0,93, mô hình ~0,89).

**Kết luận:** kiến trúc đầu ra và siêu tham số đã gần hết dư địa; phần còn lại nằm ở chất lượng nhãn (LLM), câu nhiều target
trái chiều, ranh giới neutral, và kích thước encoder.

---

## 7. Lỗi đã phát hiện và các kết luận đã rút lại

| Vấn đề | Ảnh hưởng | Xử lý |
|---|---|---|
| Macro-F1 tính cả các lớp không xuất hiện | Cột "FiQA vs nhãn aspect người" bị thấp (0,317 thay vì 0,476) | Sửa, tính lại từ file dự đoán |
| FinBERT không nạp được với transformers 5.x | Lượt Kaggle đầu dừng | Thêm cách nạp dự phòng |
| Bộ lọc loại nhầm tên bắt đầu bằng "the" | 3/40 câu tin Việt Nam mất hết target ở lượt thử | Sửa bộ lọc, dữ liệu cũ không ảnh hưởng |
| Đầu ra sentiment có thứ tự không bao giờ đoán neutral | Ablation `ord`, `all` lượt đầu vô hiệu | Sửa khởi tạo ngưỡng, chạy lại |
| "Train gộp làm giảm nhớ tên công ty" | Không lặp lại ở encoder khác | Rút lại |
| "Mô hình còn đang học ở epoch 10" | Thực ra là do learning rate giảm dần | Rút lại; giữ 10 epoch |
| `hier` +0,9 ở seed 44 | Trung bình 3 seed −0,2 | Chỉ kết luận trên 3 seed |

---

## 8. Hạn chế và việc tiếp theo

**Hạn chế:** xử lý từng câu (không hiểu tham chiếu sang câu khác); aspect và một phần target/sentiment là nhãn LLM; tập test
FiQA nhỏ (30 cặp neutral); chưa có số liệu trên tin Việt Nam.

**Việc tiếp theo, theo thứ tự ưu tiên:**
1. **Đánh giá trên tin Việt Nam:** nhóm hoàn thành 3 file kiểm tra (300 câu) → tập test chuẩn đúng miền triển khai.
2. **Thích nghi miền (hướng 2):** pretrain tiếp RoBERTa trên tin Việt Nam đã crawl, thêm phần train tin Việt Nam có nhãn LLM.
3. **Baseline LLM** (ChatGPT, Gemini, zero/few-shot) theo biên bản họp; script chấm bộ ba đã nhận được output kiểu LLM.
4. **Ghép vào dashboard:** xuất đúng các dòng cho bảng `triplets` (cần chốt aspect 21 lớp hay 11 lớp, `canonical_id`, `target_type`).

---

## Phụ lục: nơi tìm chi tiết

| Nội dung | File |
|---|---|
| Hồ sơ dữ liệu, so sánh bộ dữ liệu | `reports/data_profile.md`, `reports/DATASET_COMPARISON.md` |
| Hiệu chỉnh sentiment, bổ sung target | `reports/sentiment_label_calibration.md`, `reports/target_completion_validation.md` |
| Tin Việt Nam | `reports/vnnews_labels.md` |
| EDA | `reports/eda/EDA.md` |
| So sánh encoder, bộ ba | `reports/encoder_comparison.md`, `reports/triplet_results.md` |
| Seed, ablation, siêu tham số, ensemble | `reports/seed_study.md`, `reports/ablation_results.md`, `reports/hparam_sweep.md`, `reports/ensemble.md` |
| Phân tích trần, bỏ phiếu aspect | `reports/ceiling_analysis.md`, `reports/aspect_votes.md` |
| Mô hình multi-task, hình kiến trúc | `docs/multitask_model.md`, `reports/figures/multitask_architecture.pdf` |
| Hướng dẫn chạy trên Kaggle | `docs/kaggle_ablation.md`, `notebooks/` |
