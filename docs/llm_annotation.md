# Gán nhãn bằng LLM: quy trình, kết quả và độ tin cậy

Tài liệu mô tả toàn bộ phần dữ liệu do LLM tạo ra trong đề tài: các nhiệm vụ, hạ tầng gán nhãn, kiểm soát chất lượng, các
phép đo độ tin cậy và cách độ tin cậy được đưa vào dữ liệu và vào đánh giá mô hình. Số liệu lấy từ các báo cáo trong
`reports/`; code ở `absa_data/`.

## 1. Tổng quan

Không bộ dữ liệu nào có đủ những gì đề tài cần: SEntFiN không có aspect và không gán hết target trong câu; FiQA có aspect
nhưng ít (1.173 cặp), không nhất quán và theo bộ nhãn khác; tin Việt Nam không có nhãn nào. LLM được dùng cho 5 nhiệm vụ:

| # | Nhiệm vụ | Đầu vào | Đầu ra | Quy mô | Prompt |
|---|---|---|---|---|---|
| 1 | **Gán aspect** | câu + target | 1 trong 21 lớp aspect + độ tin cậy | 21.189 cặp (SEntFiN, FiQA, FinEntity) | `v1-6a74660b` |
| 2 | **Sentiment "cầu nối"** | câu + target | negative / neutral / positive theo quy ước SEntFiN + độ tin cậy | SEntFiN valid (kiểm định), FiQA (hiệu chỉnh ngưỡng), mọi target do LLM bổ sung | `s1-712b7e41` |
| 3 | **Bổ sung target** | câu + các target đã có | các target còn thiếu + loại target + độ tin cậy | 11.790 câu (SEntFiN, FiQA) → 3.567 target | `t1-a9946430` |
| 4 | **Gán bộ ba cho tin Việt Nam** | câu | target (nhiệm vụ 3, không có target cho trước) → sentiment (2) → aspect (1) | 1.679 câu → 3.623 bộ ba | 3 prompt trên |
| 5 | **Bỏ phiếu lại aspect** | câu + target | aspect, chạy thêm ở 2 mức suy luận | 4.558 cặp | `v1-6a74660b` |

Mô hình: `gpt-6-luna` qua OpenAI Responses API (một mô hình suy luận; chỉ chỉnh được mức `reasoning_effort`, không có
temperature).

## 2. Hạ tầng gán nhãn

Code chung: `absa_data/annotate.py` (class `Annotator`, `LabelTask`), `absa_data/completion.py` (`TargetCompleter`).

### 2.1. Yêu cầu và định dạng
- **Gom lô:** mỗi request chứa 10 văn bản cùng mọi target của chúng; nhiều request chạy song song (4–6 luồng).
- **Output có cấu trúc:** JSON schema chặt (`strict: true`); trường nhãn là enum, nên mô hình không thể trả về nhãn ngoài
  danh sách. Mỗi nhãn kèm `confidence` ∈ {high, medium, low}.
- **Không lưu phía nhà cung cấp:** `store=False`.

### 2.2. Kiểm soát lỗi
- **Ghi lại target (target echo):** với nhiệm vụ 1 và 2, mô hình phải trả về chính chuỗi target cạnh mỗi nhãn; code so khớp
  với target đã gửi. Kiểm tra này được thêm sau khi pilot phát hiện lỗi **lệch nhãn**: khi chỉ dùng khoá vị trí, mô hình đôi
  khi dịch nhãn sang target bên cạnh trong cùng lô (~10% nhãn bị sai theo cách này, ví dụ "DLF's Q3 profits fall 30%" bị gán
  Market/Equity Market). Sau khi thêm kiểm tra: 0/1.180 request bị từ chối.
- **Thử lại và chia nhỏ:** output sai schema hoặc không khớp target thì gửi lại (tối đa 3 lần); vẫn sai thì chia đôi lô và
  gửi lại đệ quy, tới mức một văn bản. Văn bản vẫn thất bại được ghi lỗi và gán lại ở lần chạy sau.
- **Hậu kiểm cho bổ sung target** (`clean_added`): chỉ nhận target **xuất hiện nguyên văn** trong câu; loại target trùng hoặc
  chồng lên target gold; loại tham chiếu không gắn được với thực thể cụ thể ("the market", "the index", "its unit", nhưng
  giữ tên riêng như "the Ministry of Finance"); bỏ chuỗi không có chữ cái; chuẩn hoá cashtag (`$AAPL` → `AAPL` nếu có trong
  câu). Vị trí span được tính lại bằng cách căn chuỗi, ưu tiên target dài trước.

### 2.3. Phiên bản và khả năng tái lập
- **Mã phiên bản prompt** = hash của nội dung prompt + schema (ví dụ `v1-6a74660b`). Mỗi nhãn ghi kèm mô hình, mã phiên bản,
  mức suy luận.
- **Cache chỉ ghi thêm** (`annotations/**.jsonl`): chạy lại chỉ gán những gì chưa có cho đúng cấu hình đó; đổi prompt thì nhãn
  cũ được đánh dấu là phiên bản cũ thay vì bị dùng lẫn. Với tin Việt Nam, câu bị crawler sửa nội dung được phát hiện bằng
  hash văn bản và gán lại riêng.
- Toàn bộ nhãn LLM được commit vào repo; build lại dữ liệu không cần gọi API.

### 2.4. Chống rò rỉ dữ liệu
- Ví dụ trong prompt chỉ lấy từ **tập train** (hoặc tự viết); có test kiểm tra không ví dụ nào thuộc valid/test.
- Ngưỡng sentiment FiQA chỉ được hiệu chỉnh trên **train + valid** của FiQA.

### 2.5. Chi phí

| Lượt | Token vào | Token ra |
|---|---|---|
| Aspect cho 3 nguồn (gồm pilot) | 3,63M (3,11M lấy từ prompt cache) | 0,63M |
| Tin Việt Nam: target / sentiment / aspect | 0,28M / 0,25M / 0,50M | 0,14M / 0,13M / 0,22M |
| Bỏ phiếu lại aspect, mức `medium` / `high` | 0,94M / 0,95M | 0,46M / 0,74M (trong đó suy luận 0,35M / 0,62M) |

Thời gian: lượt aspect đầy đủ cho SEntFiN ~12 phút; tin Việt Nam ~10 phút; bỏ phiếu lại ~25 phút.

## 3. Từng nhiệm vụ

### 3.1. Gán aspect (nhiệm vụ 1)
- **Bộ nhãn:** 21 lớp, 5 nhóm (`reports/ASPECT_GUIDELINES.md`): định nghĩa từng lớp, 8 quy tắc phân xử cho các trường hợp
  dễ nhầm, 20 ví dụ. Một cặp nhận đúng một lớp.
- **Cấu hình:** mức suy luận `low`, 10 văn bản/request.
- **Kết quả:** 81% nhãn `high`, 19% `medium`/`low`.

### 3.2. Sentiment "cầu nối" (nhiệm vụ 2)
- **Vai trò:** mô phỏng cách SEntFiN gán sentiment, để (a) hiệu chỉnh ngưỡng cắt điểm FiQA thành 3 lớp cho cùng nghĩa với
  SEntFiN, (b) gán sentiment cho các target do LLM bổ sung.
- **Prompt:** quy ước SEntFiN + 21 ví dụ lấy từ SEntFiN train.
- **Hiệu chỉnh ngưỡng** (`reports/sentiment_label_calibration.md`): tìm ngưỡng cắt điểm FiQA khớp nhất với nhãn cầu nối trên
  939 cặp FiQA train + valid; khoảng tin cậy bootstrap 95% quyết định có dời ngưỡng FinBen (±0,1) hay không. Kết quả:
  negative < −0,1 ≤ neutral < 0,22 ≤ positive. Nhãn FiQA cuối cùng vẫn tính từ điểm của người, LLM chỉ dùng để chọn ngưỡng.

### 3.3. Bổ sung target (nhiệm vụ 3)
- **Lý do:** SEntFiN và FiQA không gán hết thực thể trong câu, nên không dùng trực tiếp để train/đánh giá bài toán tìm target.
- **Prompt:** định nghĩa target (thực thể mà câu đưa thông tin tài chính hoặc nhận định về nó) kèm 10 loại target; 5 quy tắc:
  có gán tổ chức được trích làm nguồn nhận định hoặc số liệu (công ty chứng khoán, Refinitiv); không gán người, chức danh,
  sản phẩm, số tiền, và không gán tiền tệ/hàng hoá chỉ đóng vai đơn vị hoặc nguyên nhân ("$5 billion", "citing a stronger
  dollar"); chép nguyên văn tên đầy đủ như trong câu; không lặp, cắt, nối dài hay chồng lên target đã có; không thiếu gì thì
  trả về danh sách rỗng. 9 ví dụ lấy từ train của FinEntity, SEntFiN và một bài đăng tự viết. Tham chiếu chung chung
  ("the market") được loại bằng bộ lọc trong code (mục 2.2), không bằng prompt.
- **Kết quả:** 3.567 target mới trong 11.790 câu; sentiment của chúng do nhiệm vụ 2 gán.

### 3.4. Bộ ba cho tin Việt Nam (nhiệm vụ 4)
Chạy nhiệm vụ 3 với danh sách target rỗng (tức là tìm toàn bộ target), rồi nhiệm vụ 2 và 1 (`reports/vnnews_labels.md`).
1.679 câu → 3.623 bộ ba; chỉ 10 câu không có target. Lượt thử 40 câu phát hiện lỗi bộ lọc loại nhầm tên bắt đầu bằng "the";
sau khi sửa, cả 40 câu đều có target.

### 3.5. Bỏ phiếu lại aspect (nhiệm vụ 5)
Gán lại aspect ở mức suy luận `medium` và `high` cho toàn bộ cặp có nhãn `medium`/`low` (3.958 cặp) và 600 cặp `high` ngẫu
nhiên trong tập test. Nhãn đa số và tỷ lệ phiếu được lưu ở `annotations/aspect_votes/votes.csv` (`reports/aspect_votes.md`).

## 4. Độ tin cậy

### 4.1. So với nhãn của người

| Nhiệm vụ | Đối chiếu với | Mẫu | Kết quả |
|---|---|---|---|
| Aspect | Nhãn aspect gốc của FiQA (ánh xạ sang 21 lớp khi không mơ hồ) | 569 cặp | Khớp lớp con **77,3% ± 3,4**; khớp nhóm lớn **88,6%**; Cohen's κ **0,72** |
| Sentiment cầu nối | Nhãn người của SEntFiN (valid) | 1.432 cặp | Accuracy **83,9% ± 1,9**; macro-F1 0,842; κ **0,758** |
| Sentiment cầu nối | Nhãn người của FinEntity | 2.131 cặp | Accuracy **90,9%** |
| Bổ sung target | Target gold của FinEntity bị ẩn một nửa | 273 câu | Recall **94,3%** (khớp chính xác), 95,7% (khớp một phần); precision **88,1%** trong phạm vi của FinEntity (công ty, chỉ số, cơ quan); 59,1% trên mọi loại vì FinEntity không gán tiền tệ, hàng hoá, ngành… |

Đối chiếu sentiment: lỗi của LLM gần như chỉ ở ranh giới neutral (neutral → negative 59, neutral → positive 70; nhầm hẳn
positive ↔ negative 23/1.432 cặp).

### 4.2. Độ tin cậy LLM tự báo có dự đoán đúng sai không?

| Nhiệm vụ | `high` | `medium` |
|---|---|---|
| Aspect (khớp nhãn FiQA) | 82,4% (84% số cặp) | 51,6% |
| Sentiment (khớp nhãn SEntFiN) | 92,9% (1.073 cặp) | 57,3% (356 cặp) |

Độ tin cậy tự báo **phân tách rõ** nhãn tốt và nhãn đáng ngờ, nên được dùng trong dữ liệu (mục 5).

### 4.3. LLM có tự nhất quán không? (nhiệm vụ 5)

| Nhóm | Cặp | Cả 3 lượt cùng nhãn | 2/3 | Cả 3 khác nhau | Hai lượt bất kỳ khớp nhau |
|---|---|---|---|---|---|
| Nhãn `high` | 600 | **97,0%** | 3,0% | 0% | 97–98% |
| Nhãn `medium`/`low` | 3.958 | **67,8%** | 30,1% | 2,1% | 74–84% |

Nhãn `high` ổn định; nhãn không chắc là **mơ hồ thật sự** (ở lượt suy luận cao, LLM vẫn đánh giá 60% số này là `medium`).
Theo nhãn đa số, 16,6% số nhãn không chắc đổi lớp, chủ yếu giữa các lớp gần nghĩa (Strategy & Operations ↔ Financial Results,
Other ↔ Outlook & Recommendations).

### 4.4. Tổng hợp mức tin cậy theo loại nhãn

| Loại nhãn | Độ tin cậy ước tính | Căn cứ |
|---|---|---|
| Aspect `high` (81%) | cao; ~82% khớp người, 97% tự nhất quán | 4.1–4.3 |
| Aspect `medium`/`low` (19%) | thấp; ~52% khớp người, 68% tự nhất quán | 4.2–4.3 |
| Sentiment cầu nối | ~84% (SEntFiN) đến ~91% (FinEntity) khớp người; sai chủ yếu ở neutral | 4.1 |
| Target bổ sung | recall ~94%, precision ~88% trong phạm vi thực thể chính | 4.1 |
| Bộ ba tin Việt Nam | chưa đo trực tiếp; đang chờ nhóm kiểm tra 300 câu test | 3.4 |

## 5. Đưa độ tin cậy vào dữ liệu

- **Truy vết nguồn gốc nhãn:** mỗi cặp có `target_source`, `sentiment_source` (`gold` / `llm`), `aspect_source`,
  `aspect_confidence`, `target_annotation` (`exhaustive` / `llm_completed`). Mọi phân tích đều tách được phần người và phần LLM.
- **Soft label sentiment:** nhãn LLM được làm mượt sang lớp kề theo tỷ lệ sai đo được ở từng mức tin cậy
  (`high` 7,1%, `medium` 42,7%, `low` 66,7%). Mô hình học ít "chắc chắn" hơn từ nhãn LLM đáng ngờ.
- **Tập golden** cho đánh giá: chỉ gồm câu mà mọi bộ ba có target và sentiment do người gán, aspect `high`.
- **Nhãn đa số và tỷ lệ phiếu** cho aspect không chắc: có sẵn để train với soft label aspect.
- **Đã thử và không giúp:** đánh trọng số loss aspect theo độ tin cậy (ablation `conf`, ngang mô hình gốc).

## 6. Ảnh hưởng tới đánh giá mô hình

Chi tiết: `reports/ceiling_analysis.md`.
- Aspect ở mọi nguồn là nhãn LLM, nên điểm aspect đo **mức khớp với LLM**, không phải với người.
- 21% bộ ba trong tập test có target và sentiment do LLM tạo; mô hình chỉ đúng 58% số bộ ba này, so với 77% ở phần do người gán.
- Cùng mô hình đạt 0,723 trên toàn bộ test nhưng **0,828 trên tập golden**: một phần khoảng cách là do nhãn, một phần do câu
  khó (LLM tự tin chính là khi câu rõ nghĩa).
- Chấm lại theo nhãn aspect đa số chỉ thay đổi F1 bộ ba +0,2 đến +0,6 điểm: nhiễu aspect giải thích tối đa ~4 điểm.
- Trần ước tính cho aspect với một mô hình học theo LLM: ~0,93 độ khớp (mô hình hiện ~0,89).

## 7. Hạn chế và khuyến nghị

**Hạn chế**
- Aspect chưa được người kiểm tra trực tiếp; đối chiếu duy nhất với người là nhãn FiQA đã ánh xạ (bộ nhãn gốc khác, chỉ 569 cặp).
- Chỉ một họ mô hình (`gpt-6-luna`): sai lệch có hệ thống của mô hình này đi thẳng vào dữ liệu và cả vào phép đo tự nhất quán.
- Độ tin cậy tự báo hữu ích nhưng không phải xác suất đã hiệu chỉnh.
- Nhãn phụ thuộc phiên bản mô hình phía nhà cung cấp; đã ghi tên mô hình và phiên bản prompt, nhưng không cố định được trọng số.
- Bộ ba tin Việt Nam là nhãn LLM hoàn toàn.

**Khuyến nghị**
1. Hoàn thành kiểm tra 300 câu test tin Việt Nam; đo mức đồng thuận giữa người với nhau (30 câu chung) và giữa người với LLM.
2. Kiểm tra bằng người một mẫu nhỏ aspect của SEntFiN (vd. 200 cặp, ưu tiên `medium`) để có con số khớp-với-người trực tiếp.
3. Khi báo cáo kết quả, luôn kèm điểm trên tập golden và ghi rõ aspect là nhãn LLM.
4. Nếu cần nhãn tốt hơn: dùng nhãn đa số hoặc thêm một mô hình LLM khác để bỏ phiếu chéo.

## Phụ lục: file và lệnh

| Nội dung | Vị trí |
|---|---|
| Prompt aspect, bộ nhãn | `absa_data/annotate.py`, `absa_data/taxonomy.py`, `reports/ASPECT_GUIDELINES.md` |
| Prompt sentiment cầu nối, hiệu chỉnh | `absa_data/calibration.py`, `reports/sentiment_label_calibration.md` |
| Prompt bổ sung target, kiểm chứng | `absa_data/completion.py`, `reports/target_completion_validation.md` |
| Tin Việt Nam | `absa_data/vnnews.py`, `reports/vnnews_labels.md` |
| Bỏ phiếu lại aspect | `absa_data/aspect_votes.py`, `reports/aspect_votes.md` |
| Nhãn LLM (cache) | `annotations/llm/`, `annotations/llm_sentiment/`, `annotations/calibration/`, `annotations/completion/`, `annotations/vnnews/`, `annotations/aspect_votes/` |

```bash
python -m absa_data annotate --source sentfin --task aspect          # nhiệm vụ 1
python -m absa_data calibrate                                        # nhiệm vụ 2 + hiệu chỉnh ngưỡng
python -m absa_data complete-targets --source sentfin                # nhiệm vụ 3
python -m absa_data vnnews                                           # nhiệm vụ 4
python -m absa_data.aspect_votes run && python -m absa_data.aspect_votes analyze   # nhiệm vụ 5
```
