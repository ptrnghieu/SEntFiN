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
| Kiến trúc chính | Multi-task (mục 4): một encoder RoBERTa, BIO + CRF, đầu ra sentiment và aspect theo span, levitated markers; 127M tham số (base) |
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

## 4. Kiến trúc chính: mô hình multi-task

![Kiến trúc](figures/multitask_architecture.png)

Mô tả đầy đủ (công thức, cách giải mã, định dạng output): `docs/multitask_model.md`. Code: `absa_models/multitask.py`.

### 4.1. Các khối

| Khối | Cấu trúc | Tham số (RoBERTa-base) |
|---|---|---|
| Encoder dùng chung | RoBERTa (base: 12 lớp, d = 768; large: 24 lớp, d = 1024), BPE phân biệt hoa/thường, tối đa 128 token | 124,6M (large: ~355M) |
| Nhánh tìm target | Linear d → 3 (O/B/I) + CRF tuyến tính, giải mã Viterbi | 2.322 |
| Biểu diễn span | **s** = tanh(W [**h**ᵢ; **h**ⱼ; trung bình **h**ᵢ..ⱼ; embedding độ dài]) ; **c** = attention từ **s** ra cả câu ; **r** = [**s**; **c**] (2d chiều) | 2,39M |
| Đầu ra sentiment | Linear 2d → 3 | 4.611 |
| Đầu ra aspect | Linear 2d → 21 | 32.277 |
| **Levitated markers** (cấu hình chọn) | Mỗi span thêm cặp `<t>` `</t>` sau câu, dùng chung position id với token đầu/cuối của span; attention mask 4 chiều: câu không nhìn thấy marker, marker nhìn câu và marker cùng cặp. **h**ᵢ, **h**ⱼ trong **s** được thay bằng vector của hai marker | +2 token trong từ vựng |
| **Tổng** | | **127,07M** (base) |

### 4.2. Huấn luyện và dự đoán
- **Loss:** L = L_CRF + λₛ · L_sentiment + λₐ · L_aspect, λₛ = λₐ = 1. L_sentiment là cross-entropy với soft label;
  L_aspect là cross-entropy trên 21 lớp. Cả ba loss cùng cập nhật encoder.
- **Teacher forcing:** lúc train, hai đầu ra nhận span gold; lúc dự đoán, chúng nhận span do CRF tìm ra.
- **Với markers:** lúc train chỉ một lần chạy encoder (marker cho span gold được chèn sẵn; câu không nhìn thấy marker nên CRF
  thấy đúng câu gốc). Lúc dự đoán: lần 1 để CRF tìm span, lần 2 có marker cho các span đó.
- **Chọn checkpoint:** F1 bộ ba trên tập valid.

### 4.3. Cấu hình cuối

| Siêu tham số | RoBERTa-base (hệ thống chính) | RoBERTa-large (điểm tốt nhất) |
|---|---|---|
| Dữ liệu train | câu có target đầy đủ của SEntFiN + FiQA + FinEntity (10.410 câu) | như bên trái |
| Cờ | `--soft --markers` | `--soft --markers` |
| Learning rate | 3e-5 cho mọi tham số | 1e-5 |
| Optimizer | AdamW, weight decay 0,01 (trừ bias, LayerNorm) | như bên trái |
| Lịch learning rate | warmup tuyến tính 10% số bước, rồi giảm tuyến tính về 0 | như bên trái |
| Batch / độ dài tối đa | 16 câu / 128 token | 16 / 128 |
| Epoch | tối đa 10, early stopping patience 3 (thực tế tốt nhất ở epoch 9–10) | như bên trái |
| Khác | dropout 0,1; cắt gradient 1,0; fp16; λₛ = λₐ = 1 | như bên trái |
| Seed | 42, 43, 44; ensemble bỏ phiếu 3 seed | như bên trái |
| Thời gian (Kaggle T4) | ~1,5 phút/epoch, ~16 phút/run | ~3,6 phút/epoch, ~36 phút/run |

### 4.4. So với pipeline
Pipeline: 3 mô hình nối tiếp (tìm target → sentiment → aspect), mô hình phân loại đọc câu có đánh dấu `<t>…</t>`, nên encoder
chạy 1 + 2k lần cho câu có k target. F1 bộ ba, toàn bộ test, 1 seed (`reports/triplet_results.md`):

| Encoder | Pipeline | Multi-task (chưa có markers) |
|---|---|---|
| RoBERTa-base | 0,709 | 0,711 |
| BERT-base-cased | 0,652 | 0,672 |
| FinBERT gốc | 0,646 | 0,666 |
| BiLSTM-GloVe | 0,587 | 0,600 |

Qua 3 seed (RoBERTa-base, `reports/seed_study.md`): multi-task 0,717 ± 0,006, pipeline 0,709 ± 0,011. Multi-task hơn ở cả 3
seed trên FiQA (+3,3) và FinEntity span + sentiment (+2,2); trên tổng thể ngang nhau trong mức dao động, với 1 mô hình thay
vì 3. 20 epoch (0,712 ± 0,013) không hơn 10 epoch.

---

## 5. Ablation và tune

### 5.1. Giao thức chung
- Encoder RoBERTa-base, 10 epoch, `--soft`; mỗi cấu hình chạy với **nhiều seed** (ablation: 42, 43, 44; tune: 42, 43).
- Báo cáo trung bình ± độ lệch chuẩn. Chạy lại RoBERTa cùng cấu hình và seed vẫn lệch tới ~2 điểm, nên chênh lệch dưới mức
  độ lệch chuẩn được coi là không khác biệt.
- **Chọn cấu hình theo F1 bộ ba trên tập valid.** Điểm test chỉ dùng để báo cáo.

### 5.2. Ablation: 7 thay đổi ở đầu ra (`reports/ablation_results.md`)

Mỗi biến thể bật **một** thay đổi so với `base`; `all` bật cả 5 thay đổi đơn; `markord` kết hợp hai.

| Biến thể | Cờ | Thay đổi | Nhắm vào |
|---|---|---|---|
| base | `--soft` | mô hình gốc | |
| hier | `--aspect-head hier` | P(lớp con) = P(nhóm lớn) × P(lớp con \| nhóm), train cả hai mức | 55% lỗi aspect là nhầm nhóm lớn |
| sent | `--sentence-context` | đầu ra aspect nhận thêm vector `<s>` | aspect thường là chủ đề cả câu |
| conf | `--aspect-confidence` | loss aspect nhân trọng số theo độ tin cậy LLM (1 / 0,5 / 0,25) | nhãn aspect LLM bị nhiễu |
| ord | `--sentiment-loss ordinal` | đầu ra sentiment có thứ tự (cumulative link, 2 ngưỡng) | 86% lỗi sentiment dính neutral |
| mark | `--markers` | levitated markers (mục 4.1) | biểu diễn riêng cho từng target |
| markord | `--markers --sentiment-loss ordinal` | mark + ord | |
| all | 5 cờ đầu | tất cả | |

Kết quả (3 seed, trung bình; độ lệch chuẩn ghi ở hai cột F1 bộ ba):

| Biến thể | **Valid bộ ba** | Test bộ ba | Span | Span+sent | Span+asp | Bộ ba (aspect mức 1) | FinEntity | SEntFiN | FiQA | Bỏ FiQA |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0,745 ± 0,001 | 0,719 ± 0,004 | 0,922 | 0,801 | 0,817 | 0,754 | 0,779 | 0,740 | **0,607** | 0,744 |
| mark | 0,745 ± 0,006 | **0,723 ± 0,002** | **0,926** | **0,806** | 0,820 | **0,757** | 0,790 | **0,745** | 0,600 | **0,750** |
| conf | **0,747 ± 0,002** | 0,719 ± 0,004 | 0,924 | 0,800 | 0,819 | 0,754 | 0,784 | 0,741 | 0,600 | 0,745 |
| all | 0,743 ± 0,004 | 0,718 ± 0,003 | 0,925 | 0,799 | **0,822** | 0,755 | 0,787 | 0,739 | 0,598 | 0,744 |
| hier | 0,741 ± 0,005 | 0,717 ± 0,006 | 0,922 | 0,797 | 0,815 | 0,753 | 0,778 | 0,741 | 0,588 | 0,745 |
| markord | 0,740 ± 0,009 | 0,713 ± 0,002 | 0,926 | 0,797 | 0,818 | 0,748 | **0,800** | 0,733 | 0,589 | 0,740 |
| ord | 0,737 ± 0,005 | 0,709 ± 0,005 | 0,922 | 0,791 | 0,815 | 0,743 | 0,796 | 0,728 | 0,590 | 0,735 |
| sent | 0,734 ± 0,013 | 0,702 ± 0,021 | 0,923 | 0,788 | 0,813 | 0,739 | 0,746 | 0,725 | 0,591 | 0,727 |

**Đọc kết quả:**
- **Trên tập valid, base, mark và conf ngang nhau** (0,745–0,747, trong độ lệch chuẩn). Theo đúng giao thức (chọn trên valid)
  thì không có thay đổi nào vượt base rõ rệt.
- **mark được chọn dựa trên test**, nơi nó hơn base nhẹ nhưng nhất quán: +0,4 điểm bộ ba (0,0 / +0,6 / +0,6 theo seed),
  span + sentiment tăng ở cả 3 seed, bỏ FiQA thì +0,6 (dương ở cả 3 seed), độ lệch chuẩn thấp nhất. Đây là một quyết định
  dùng thông tin test: mức tăng của mark nên được báo cáo là "nhỏ, chưa khẳng định được trên valid".
- **sent và ord làm kém đi** ở cả valid lẫn test. ord giảm 38% lỗi nhầm positive ↔ negative (133 → 83) nhưng tăng lỗi ở neutral
  (739 → 857). hier không giúp, FiQA kém hơn ở cả 3 seed.
- Không thay đổi nào ở đầu ra tăng quá 1 điểm: khớp với phân tích trần (mục 6).
- Lần chạy đầu của ord và all vô hiệu vì lỗi khởi tạo ngưỡng (không bao giờ đoán neutral); bảng trên là bản chạy lại sau khi sửa.

### 5.3. Tune siêu tham số (`reports/hparam_sweep.md`)

Trên cấu hình mark, 2 seed (42, 43); `ref` là mark của ablation.

| Cấu hình | learning rate | LR riêng cho tagger/CRF/đầu ra | Khác | **Valid bộ ba** | Test bộ ba | Test span+sent | Test span+asp | Test FiQA | Test bỏ FiQA |
|---|---|---|---|---|---|---|---|---|---|
| **ref** | 3e-5 | = learning rate | | **0,748 ± 0,003** | 0,724 ± 0,002 | 0,806 | 0,822 | 0,601 | 0,751 |
| hlr | 3e-5 | 1e-3 | | 0,746 ± 0,005 | 0,722 ± 0,001 | 0,805 | 0,821 | 0,581 | 0,753 |
| lr2 | 2e-5 | 1e-3 | | 0,746 ± 0,002 | 0,727 ± 0,008 | 0,806 | 0,822 | 0,607 | 0,753 |
| bs32 | 3e-5 | 1e-3 | batch 32 | 0,746 ± 0,002 | 0,723 ± 0,001 | 0,808 | 0,818 | 0,597 | 0,751 |
| lams | 3e-5 | 1e-3 | λₛ = 2 | 0,742 ± 0,003 | 0,718 ± 0,006 | 0,804 | 0,820 | 0,579 | 0,749 |
| lr5 | 5e-5 | 1e-3 | | 0,739 ± 0,001 | 0,726 ± 0,001 | 0,809 | 0,822 | 0,598 | 0,755 |

- **Không cấu hình nào vượt mặc định trên valid**; test nằm trong 0,718–0,727 (trong mức dao động) → giữ mặc định.
- Chọn theo test sẽ dẫn tới lr2 hoặc lr5; lr5 lại có valid thấp nhất. Đây là ví dụ cho lý do phải chọn trên valid.
- Số epoch đã được tune riêng ở lượt seed: 20 epoch không hơn 10.

### 5.4. Encoder lớn và ensemble (`reports/ensemble.md`)
- **Ensemble:** bỏ phiếu trên file dự đoán (giữ span ≥ 2/3 mô hình, nhãn theo đa số), quy tắc cố định trước.
- **RoBERTa-large:** cùng cấu hình mark, learning rate 1e-5, 3 seed. Valid bộ ba 0,754–0,758 (base 0,745–0,750).

| Hệ thống | Toàn bộ test | Bỏ FiQA | Golden | Golden, bỏ FiQA |
|---|---|---|---|---|
| RoBERTa-base, 1 mô hình | 0,723 ± 0,002 | 0,750 | 0,828 | 0,847 |
| RoBERTa-base, ensemble 3 seed | 0,734 | 0,760 | 0,837 | **0,857** |
| RoBERTa-large, 1 mô hình | 0,740 ± 0,008 | 0,762 | 0,835 | 0,849 |
| **RoBERTa-large, ensemble 3 seed** | **0,748** | **0,767** | **0,843** | 0,855 |
| *Pipeline RoBERTa-base, 1 mô hình (đối chứng)* | *0,709 ± 0,011* | *0,741* | *0,811* | *0,833* |
| *Pipeline RoBERTa-base, ensemble 3 seed (đối chứng)* | *0,721* | *0,751* | *0,823* | *0,844* |

- Ensemble +1–1,4 điểm ở mọi mức. Large +1,7 điểm mỗi mô hình (dương ở cả 3 seed), tăng ở sentiment và aspect, chủ yếu trên
  FiQA; tìm span không đổi (~0,93). Trên tin tức có nhãn sạch, large và base ngang nhau.
- Lựa chọn large so với base được xác nhận trên valid (0,754–0,758 so với 0,745–0,750), không chỉ trên test.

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
| Chọn `mark` dựa vào điểm test | Trên valid, `mark` ngang `base` (0,745) và `conf` (0,747) | Ghi rõ mức tăng là nhỏ, chưa khẳng định trên valid; các lượt sau (tune, large) chọn theo valid |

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
