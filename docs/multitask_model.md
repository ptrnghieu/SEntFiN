# Mô hình multi-task trích xuất bộ ba (target, aspect, sentiment)

Tài liệu mô tả mô hình chính của đề tài (hướng 1): **một** mô hình nhận một câu tin tài chính và trả về mọi bộ ba
(target, aspect, sentiment) trong câu. Code: `absa_models/multitask.py` (class `MultiTask`). Hình kiến trúc:
[`reports/figures/multitask_architecture.pdf`](../reports/figures/multitask_architecture.pdf).

![Kiến trúc](../reports/figures/multitask_architecture.png)

Mục lục: [1. Bài toán](#1-bài-toán) · [2. Kiến trúc](#2-kiến-trúc) · [3. Huấn luyện](#3-huấn-luyện) ·
[4. Dự đoán](#4-dự-đoán) · [5. Dữ liệu](#5-dữ-liệu) · [6. Đánh giá](#6-đánh-giá) · [7. Kết quả](#7-kết-quả) ·
[8. Các cải tiến tuỳ chọn](#8-các-cải-tiến-tuỳ-chọn) · [9. Chạy mô hình](#9-chạy-mô-hình) ·
[10. Hạn chế](#10-hạn-chế)

---

## 1. Bài toán

**Đầu vào:** một câu (tiêu đề hoặc câu trong thân bài), xử lý độc lập, không có ngữ cảnh của cả bài báo.

**Đầu ra:** danh sách bộ ba, mỗi bộ gồm:

| Thành phần | Giá trị |
|---|---|
| target | một đoạn liên tục trong câu (vị trí ký tự `start`, `end`): công ty, chỉ số, cơ quan, tiền tệ, hàng hoá, ngành… |
| aspect | 1 trong 21 lớp, dạng `Nhóm/Lớp` (5 nhóm: Corporate, Stock, Market, Economy, Other), xem `reports/ASPECT_GUIDELINES.md` |
| sentiment | `negative`, `neutral` hoặc `positive`, đối với **chính target đó** (một câu có thể có các target trái chiều) |

Ví dụ: *"Vingroup shares rose while VN-Index fell"* →
`(Vingroup, Stock/Price Movement, positive)`, `(VN-Index, Market/Equity Market, negative)`.

Câu không có target nào cho danh sách rỗng.

## 2. Kiến trúc

Cấu hình đã chạy và báo cáo: encoder `roberta-base`, cờ `--soft`, các cải tiến ở mục 8 đều tắt.
Tổng **127,07 triệu tham số**.

| Khối | Cấu trúc | Tham số |
|---|---|---|
| Encoder | `roberta-base`: 12 lớp Transformer, $d = 768$, 12 head, feed-forward 3072, từ vựng BPE 50.265 (phân biệt hoa/thường) | 124.645.632 |
| Tagger | Linear $768 \to 3$ (O, B, I) | 2.307 |
| CRF | Ma trận chuyển 3×3, điểm bắt đầu và kết thúc | 15 |
| Width embedding | Embedding(33, 32), độ dài span từ 0 đến 32 token | 1.056 |
| Span projection | Linear $2336 \to 768$ + tanh | 1.794.816 |
| Attention query | Linear $768 \to 768$, không bias | 589.824 |
| Đầu ra sentiment | Linear $1536 \to 3$ | 4.611 |
| Đầu ra aspect | Linear $1536 \to 21$ | 32.277 |

### 2.1. Đầu vào và tách token

Câu được tách bằng tokenizer BPE của RoBERTa, tối đa 128 token (câu dài nhất trong dữ liệu hiện có là 127),
kèm vị trí ký tự của từng token (`offset_mapping`). Nhãn BIO gán ở mức token con:

- `B` cho token đầu tiên của target, `I` cho các token còn lại của target, `O` cho phần còn lại;
- token đặc biệt `<s>`, `</s>` không mang nhãn (bỏ qua khi tính loss và khi giải mã).

Khi hai target gold chồng lấn nhau, chỉ giữ target đứng trước. Target nằm ngoài 128 token đầu bị bỏ.

### 2.2. Encoder dùng chung

$$
\mathbf{H} = [\mathbf{h}_0, \dots, \mathbf{h}_{n-1}] = \mathrm{RoBERTa}(x_0, \dots, x_{n-1}), \quad \mathbf{h}_t \in \mathbb{R}^{768}
$$

Dropout 0,1 được áp lên $\mathbf{H}$ trước khi đưa vào các nhánh. Cả ba nhánh dùng chung $\mathbf{H}$, nên
cả ba loss cùng cập nhật encoder.

### 2.3. Nhánh trích xuất target: tagger + CRF

Điểm emission cho mỗi token: $\mathbf{e}_t = W_e \mathbf{h}_t + \mathbf{b}_e \in \mathbb{R}^3$. CRF tuyến tính
cộng thêm điểm chuyển nhãn $A_{y_{t-1}, y_t}$:

$$
\mathrm{score}(\mathbf{y}) = \sum_t \left( e_{t, y_t} + A_{y_{t-1}, y_t} \right) + \text{start}_{y_0} + \text{end}_{y_{T}}
$$

CRF chạy trên các token thật; vị trí 0 (`<s>`) luôn được giữ trong mask làm điểm neo với nhãn `O`, vì CRF cần
vị trí đầu tiên hợp lệ.

### 2.4. Biểu diễn mỗi span

Với span từ token $i$ đến token $j$:

$$
\overline{\mathbf{h}}_{i:j} = \frac{1}{j - i + 1} \sum_{t=i}^{j} \mathbf{h}_t, \qquad
\mathbf{w}_{j-i} = \mathrm{Emb}_{\text{width}}\big(\min(j - i, 32)\big) \in \mathbb{R}^{32}
$$

$$
\mathbf{s} = \tanh\left( W_s \, [\mathbf{h}_i; \mathbf{h}_j; \overline{\mathbf{h}}_{i:j}; \mathbf{w}_{j-i}] + \mathbf{b}_s \right) \in \mathbb{R}^{768}
$$

Attention từ span ra toàn câu (mọi token thật, kể cả `<s>`, `</s>`):

$$
\alpha_t = \mathrm{softmax}_t\left( (W_q \mathbf{s})^\top \mathbf{h}_t \right), \qquad
\mathbf{c} = \sum_t \alpha_t \mathbf{h}_t
$$

$$
\mathbf{r} = \mathrm{Dropout}\big([\mathbf{s}; \mathbf{c}]\big) \in \mathbb{R}^{1536}
$$

$\mathbf{s}$ mô tả chính target, $\mathbf{c}$ là phần ngữ cảnh trong câu mà target "chú ý" tới
(ví dụ "rose", "fell").

### 2.5. Hai đầu ra

$$
P(\text{sentiment} \mid \mathbf{r}) = \mathrm{softmax}(W_{\text{sent}} \mathbf{r} + \mathbf{b}), \qquad
P(\text{aspect} \mid \mathbf{r}) = \mathrm{softmax}(W_{\text{asp}} \mathbf{r} + \mathbf{b})
$$

## 3. Huấn luyện

### 3.1. Hàm loss

$$
\mathcal{L} = \mathcal{L}_{\text{CRF}} + \lambda_s \, \mathcal{L}_{\text{sent}} + \lambda_a \, \mathcal{L}_{\text{asp}}, \qquad \lambda_s = \lambda_a = 1
$$

| Thành phần | Định nghĩa |
|---|---|
| $\mathcal{L}_{\text{CRF}}$ | negative log-likelihood của chuỗi nhãn BIO gold, trung bình theo câu |
| $\mathcal{L}_{\text{sent}}$ | cross-entropy với **soft label**: $-\sum_k q_k \log p_k$, trong đó $q = (p_{\text{neg}}, p_{\text{neu}}, p_{\text{pos}})$ của cặp. Không có `--soft` thì $q$ là one-hot |
| $\mathcal{L}_{\text{asp}}$ | cross-entropy trên 21 lớp; cặp không có nhãn aspect được bỏ qua |

Soft label sentiment (xem `reports/sentiment_label_calibration.md`):
- FiQA (điểm liên tục): xác suất mỗi lớp khi điểm thật ~ Normal(điểm, σ = 0,083) quanh hai ngưỡng.
- Nhãn người của SEntFiN và FinEntity: làm mượt sang lớp kề bên với tỷ lệ lệch đo được (4,37%).
- Nhãn LLM: làm mượt theo độ tin cậy LLM báo (high 7,1%, medium 42,7%, low 66,7%).

**Teacher forcing:** khi train, hai đầu ra chỉ nhận **span gold**. Khi dự đoán, chúng nhận span do CRF tìm ra.

### 3.2. Thiết lập

| | Giá trị |
|---|---|
| Optimizer | AdamW, weight decay 0,01 (không áp cho bias và LayerNorm) |
| Learning rate | 3e-5 cho mọi tham số (`--head-lr` có thể đặt riêng cho tagger, CRF và các đầu ra; chưa dùng) |
| Lịch learning rate | warmup tuyến tính trong 10% số bước đầu, rồi giảm tuyến tính về 0 |
| Batch, độ dài | 16 câu, tối đa 128 token |
| Epoch | tối đa 10, early stopping patience 3 |
| Khác | cắt gradient ở 1,0; mixed precision fp16; seed 42 |
| Chọn checkpoint | F1 bộ ba trên tập valid (`all triplet`) |
| Thời gian | khoảng 1,5 phút mỗi epoch trên Kaggle T4, khoảng 15 phút cho 10 epoch |

Code chung cho vòng train: `train_loop` trong `absa_models/common.py`.

## 4. Dự đoán

1. Encoder đọc câu **một lần**, cho $\mathbf{H}$.
2. CRF giải mã Viterbi ra chuỗi nhãn. Ghép span: `B` mở span mới; `I` nối vào span đang mở, hoặc mở span mới
   nếu không có span nào đang mở; `O` đóng span.
3. Mỗi span được biểu diễn như mục 2.4, rồi gán sentiment và aspect bằng argmax.
4. Vị trí ký tự lấy từ `offset_mapping`: `start` của token đầu, `end` của token cuối. Vị trí này tính trên đúng
   chuỗi đầu vào, nên khớp với `sentences.text` của dashboard nếu đưa nguyên chuỗi vào.

Output (`predictions.jsonl`, mỗi câu một dòng):

```json
{"text_id": "finentity-0-0",
 "triplets": [{"target": "Johnson & Johnson", "start": 0, "end": 17,
               "sentiment": "positive", "sentiment_confidence": 0.999,
               "aspect": "Corporate/Financial Results", "aspect_confidence": 0.965}]}
```

So với pipeline (3 mô hình nối tiếp), multi-task đọc mỗi câu 1 lần thay vì $1 + 2k$ lần với $k$ target.

## 5. Dữ liệu

Train trên các câu có **danh sách target đầy đủ** của ba nguồn (`data/processed/<nguồn>/`):

| Nguồn | Câu train | Target | Nguồn nhãn |
|---|---|---|---|
| FinEntity | 1.098 | người gán, đầy đủ | target, sentiment: người; aspect: LLM |
| SEntFiN | 8.542 | người gán + LLM bổ sung | sentiment: người (target gốc) hoặc LLM (target bổ sung); aspect: LLM |
| FiQA | 770 | người gán + LLM bổ sung | sentiment: điểm của người (target gốc) hoặc LLM; aspect: LLM |
| **Tổng** | **10.410** | | |

Split cố định theo nhóm, các câu gần trùng luôn nằm cùng một phía (`splits/`). FiQA giữ split chính thức.

## 6. Đánh giá

`absa_models/triplets.py` chấm theo **khớp chính xác vị trí span**, micro P/R/F1, ở 5 mức và theo từng nguồn:

| Mức | Một dự đoán đúng khi |
|---|---|
| `span` | đúng vị trí target |
| `span+sentiment` | đúng vị trí và sentiment |
| `span+aspect` | đúng vị trí và aspect |
| `triplet` | đúng cả ba (chỉ số chính) |
| `triplet (aspect level 1)` | đúng vị trí, sentiment và nhóm aspect |

FinEntity là thước đo đáng tin nhất cho target và sentiment (nhãn người đầy đủ). Aspect ở mọi nguồn là nhãn LLM,
nên điểm aspect đo mức khớp với LLM chứ không phải với người.

## 7. Kết quả

Tập test, Kaggle T4, 1 seed (chi tiết: `reports/triplet_results.md`, `reports/encoder_comparison.md`).

**F1 bộ ba, toàn bộ tập test (1.439 câu):**

| Encoder | Pipeline | Multi-task |
|---|---|---|
| RoBERTa-base | 0,709 | **0,711** |
| BERT-base-cased | 0,652 | **0,672** |
| FinBERT-pretrain | 0,646 | **0,666** |
| BiLSTM-GloVe | 0,587 | **0,600** |

**RoBERTa multi-task theo từng mức:**

| Nguồn | span | span+sentiment | span+aspect | triplet | triplet (aspect mức 1) |
|---|---|---|---|---|---|
| Tất cả | 0,922 | 0,795 | 0,812 | 0,711 | 0,747 |
| FinEntity | 0,956 | 0,897 | 0,809 | 0,777 | 0,828 |
| SEntFiN | 0,920 | 0,799 | 0,835 | 0,729 | 0,752 |
| FiQA | 0,911 | 0,728 | 0,725 | 0,604 | 0,684 |

**Phân tích lỗi** (2.365 bộ ba gold): đúng 72,0%; sai sentiment 10,3%; sai aspect 8,5%; sai cả hai 2,5%;
sai ranh giới span 3,6%; bỏ sót target 3,0%; ngoài ra có 218 span thừa. Khoảng ¾ lỗi nằm ở việc gán nhãn cho span,
không phải ở việc tìm span:
- 86% lỗi sentiment dính tới lớp neutral (nhầm positive/negative hẳn chỉ có 43 trường hợp);
- 55% lỗi aspect là nhầm sang nhóm lớn khác; các cặp hay nhầm: M&A ↔ Strategy, Outlook ↔ Price Movement.

**Qua 3 seed** (RoBERTa, `reports/seed_study.md`): multi-task 10 epoch **0,717 ± 0,006**, pipeline 0,709 ± 0,011,
multi-task 20 epoch 0,712 ± 0,013 (F1 bộ ba, toàn bộ tập test). Multi-task hơn pipeline ở cả 3 seed trên FiQA
(+3,3 điểm) và trên FinEntity span+sentiment (+2,2 điểm); trên toàn bộ tập test thì ngang nhau trong phạm vi dao
động giữa các seed. 20 epoch không giúp, nên giữ 10 epoch. Chạy lại cùng cấu hình RoBERTa vẫn lệch tới khoảng 2
điểm, nên chỉ so sánh các hệ thống qua nhiều seed.

## 8. Các cải tiến tuỳ chọn

Mỗi cải tiến là một cờ, mặc định tắt. `scripts/run_ablation.sh` so từng cờ với bản gốc qua 3 seed
(hướng dẫn chạy trên nhiều notebook: `docs/kaggle_ablation.md`).

### (8) Aspect hai tầng: `--aspect-head hier`

Thêm đầu ra nhóm lớn $W_{l1} \in \mathbb{R}^{5 \times d}$. Xác suất lớp con là tích:

$$
\log P(a) = \log \mathrm{softmax}(W_{l1}\mathbf{r})_{g(a)} + \Big( z_a - \log \sum_{a' : g(a') = g(a)} e^{z_{a'}} \Big),
\qquad \mathbf{z} = W_{\text{asp}}\mathbf{r}
$$

với $g(a)$ là nhóm của lớp $a$. Phân phối 21 lớp vẫn cộng lại bằng 1, và gộp theo nhóm thì khớp đúng đầu ra
nhóm lớn. Loss là cross-entropy trên $\log P(a)$, nên học cả hai mức. Nhắm vào lỗi nhầm sang nhóm lớn khác.

### (10) Vector câu cho aspect: `--sentence-context`

Đầu ra aspect nhận $[\mathbf{r}; \mathbf{h}_0]$ (thêm vector `<s>`, 2304 chiều). Aspect thường là chủ đề của cả
câu chứ không chỉ của target.

### (11) Trọng số theo độ tin cậy LLM: `--aspect-confidence`

$$
\mathcal{L}_{\text{asp}} = \frac{\sum_k w_k \, \mathrm{NLL}_k}{\sum_k w_k}, \qquad w = 1 \;(\text{high}),\; 0{,}5 \;(\text{medium}),\; 0{,}25 \;(\text{low})
$$

Trọng số chỉnh được: `--aspect-confidence high=1,medium=0.7,low=0.3`. Giảm ảnh hưởng của nhãn LLM không chắc chắn
(khoảng 20% nhãn là medium hoặc low).

### (5) Sentiment có thứ tự: `--sentiment-loss ordinal`

Đầu ra sentiment thành một điểm vô hướng $z = \mathbf{w}^\top\mathbf{r}$ với hai ngưỡng có thứ tự
$\theta_1 < \theta_2 = \theta_1 + \mathrm{softplus}(\delta)$:

$$
P(y \ge \text{neu}) = \sigma(z - \theta_1), \quad P(y = \text{pos}) = \sigma(z - \theta_2)
$$

$$
P(\text{neg}) = 1 - \sigma(z - \theta_1), \quad P(\text{neu}) = \sigma(z - \theta_1) - \sigma(z - \theta_2)
$$

Loss là hai binary cross-entropy với đích tích luỹ $q_{\text{neu}} + q_{\text{pos}}$ và $q_{\text{pos}}$.
Mô hình bị phạt nặng hơn khi nhầm positive thành negative so với khi nhầm sang neutral.

### (12) Levitated markers: `--markers`

Theo PL-Marker (Ye et al., 2022). Với mỗi span $(i, j)$, chèn một cặp token `<t>`, `</t>` **sau câu**:

- `<t>` dùng chung position id với token $i$, `</t>` với token $j$;
- attention mask 4 chiều: token của câu chỉ nhìn câu, nên $\mathbf{H}$ của câu **không đổi**; marker nhìn câu và
  marker cùng cặp với nó.

Trong công thức $\mathbf{s}$, $\mathbf{h}_i$ và $\mathbf{h}_j$ được thay bằng vector của `<t>` và `</t>`.
Mỗi target có một biểu diễn riêng "biết mình là target", như câu có đánh dấu trong pipeline, nhưng vẫn trong một
mô hình. Lúc train chỉ cần một lần chạy encoder (marker cho span gold); lúc dự đoán chạy thêm một lần cho các span
CRF tìm được. Test kiểm tra rằng output của câu giống hệt khi có và không có marker, với cả BERT lẫn RoBERTa.
Nhắm vào FinEntity, nơi pipeline đang hơn multi-task (0,792 so với 0,777).

### Kết quả ablation (RoBERTa, 3 seed, `reports/ablation_results.md`)

| Biến thể | F1 bộ ba (toàn bộ) | F1 bộ ba (bỏ FiQA) |
|---|---|---|
| base | 0,719 ± 0,004 | 0,744 ± 0,005 |
| **mark** | **0,723 ± 0,002** | **0,750 ± 0,003** |
| conf | 0,719 ± 0,004 | 0,745 |
| hier | 0,717 ± 0,006 | 0,745 |
| all | 0,718 ± 0,003 | 0,744 |
| markord | 0,713 ± 0,002 | 0,740 |
| ord | 0,709 ± 0,005 | 0,735 |
| sent | 0,702 ± 0,021 | 0,727 |

Chỉ levitated markers giúp (nhỏ nhưng nhất quán ở sentiment); cấu hình cuối là `--soft --markers`.

### Encoder lớn và ensemble (`reports/ensemble.md`)

| Hệ thống | Bộ ba (toàn bộ test) | Bỏ FiQA | Tập golden | Golden, bỏ FiQA |
|---|---|---|---|---|
| RoBERTa-base, 1 mô hình | 0,723 ± 0,002 | 0,750 | 0,828 | 0,847 |
| RoBERTa-base, ensemble 3 seed | 0,734 | 0,760 | 0,837 | **0,857** |
| RoBERTa-large, 1 mô hình | 0,740 ± 0,008 | 0,762 | 0,835 | 0,849 |
| **RoBERTa-large, ensemble 3 seed** | **0,748** | **0,767** | **0,843** | 0,855 |

Bản large tăng ở sentiment và aspect (tìm span không đổi), chủ yếu trên FiQA và các phần nhãn khó; trên tin tức có
nhãn sạch thì ngang bản base.

## 9. Chạy mô hình

```bash
python -m absa_data build                                      # dữ liệu (cần quyền truy cập FiQA)
python -m absa_models.multitask --model roberta-base --soft   # cấu hình đã báo cáo
python -m absa_models.multitask --model roberta-base --soft \
    --aspect-head hier --sentence-context --aspect-confidence --sentiment-loss ordinal --markers
```

Kết quả ghi vào `runs/multitask/<encoder>/<tên run>/`: `metrics.json`, `metrics.md` (điểm valid và test theo từng
mức, từng nguồn), `predictions.jsonl`, `best.pt`. Encoder khác chọn bằng `--model` (ví dụ `bert-base-cased`,
`yiyanghkust/finbert-pretrain`, `lstm`).

| File | Nội dung |
|---|---|
| `absa_models/multitask.py` | mô hình, dữ liệu, levitated markers, CLI |
| `absa_models/common.py` | vòng train, tải encoder và tokenizer |
| `absa_models/triplets.py` | chấm bộ ba |
| `absa_models/pipeline.py` | baseline pipeline để so sánh |
| `scripts/run_triplets.sh`, `run_seeds.sh`, `run_ablation.sh` | các lượt chạy trên Kaggle |
| `tests/test_models.py` | test: học được trên dữ liệu nhỏ, phân phối hợp lệ, bất biến của marker |

## 10. Hạn chế

- **Chỉ xử lý từng câu:** không giải được tham chiếu sang câu khác ("the bank said…").
- **Target phải liên tục và không chồng lấn:** BIO không biểu diễn được target lồng nhau.
- **Lỗi tìm span vẫn truyền sang nhãn:** span sai ranh giới thì cả bộ ba sai.
- **Lệch giữa train và dự đoán:** đầu ra chỉ thấy span gold khi train, nhưng gặp span do CRF đoán khi dự đoán.
- **Aspect và một phần sentiment là nhãn LLM:** điểm trên các mức có aspect đo độ khớp với LLM. Trần thực tế thấp
  hơn 1,0.
- **Lệch miền:** dữ liệu train chủ yếu là tiêu đề tin Ấn Độ, Anh, Mỹ (trung vị 16 token), còn tin Việt Nam là câu
  thân bài dài hơn (trung vị 40 token), với phân bố aspect khác hẳn. Chưa có điểm trên tin Việt Nam; cần tập test 300
  câu do nhóm kiểm tra.
- **Chưa đủ seed:** các con số ở mục 7 là 1 seed.
