# Ảnh hưởng của Domain Shift lên mô hình Deep Learning: WILDS – Camelyon17

## 1. Giới thiệu dự án

Dự án nghiên cứu ảnh hưởng của dịch chuyển phân phối (Distribution Shift) đến khả năng tổng quát hóa của mô hình học sâu khi dữ liệu huấn luyện và dữ liệu đánh giá đến từ các bệnh viện khác nhau. Bộ dữ liệu Camelyon17-WILDS được sử dụng cho bài toán phân loại ảnh mô bệnh học, trong đó mỗi bệnh viện được xem là một miền dữ liệu (domain).

### 1.1. Câu hỏi nghiên cứu

- **Q1 – Domain Shift:** Hiệu năng của mô hình suy giảm bao nhiêu khi chuyển từ dữ liệu trong phân phối (ID) sang dữ liệu ngoài phân phối (OOD)?
- **Q2 – Data Augmentation:** Tăng cường dữ liệu có cải thiện khả năng tổng quát hóa ngoài phân phối không?
- **Q3 – Average Risk và Worst-Domain Risk:** Tối ưu rủi ro trung bình hay rủi ro miền xấu nhất phù hợp hơn trong điều kiện dịch chuyển phân phối?

### 1.2. Thiết kế thực nghiệm

Các cấu hình sử dụng cùng kiến trúc ResNet-18 với trọng số khởi tạo từ ImageNet, hàm mất mát Cross Entropy và bộ tối ưu Adam. Hai yếu tố được khảo sát là phương pháp tối ưu và tăng cường dữ liệu.

| Mã cấu hình | Phương pháp tối ưu | Tăng cường dữ liệu |
|---|---|---|
| `erm` | ERM | Không |
| `erm_aug` | ERM | Có |
| `group_dro` | Group DRO | Không |
| `group_dro_aug` | Group DRO | Có |

ERM tối thiểu hóa mất mát trung bình trên các mẫu huấn luyện. Group DRO hướng đến giảm rủi ro của nhóm có mất mát lớn nhất bằng cách điều chỉnh trọng số giữa các nhóm bệnh viện trong quá trình huấn luyện.

| Tham số | Cấu hình thực nghiệm |
|---|---|
| Kiến trúc | ResNet-18, pretrained ImageNet |
| Hàm mất mát | Cross Entropy |
| Bộ tối ưu | Adam |
| Số lớp đầu ra | 2 |
| Số vòng huấn luyện | 15 epoch |
| Kích thước lô | 16 |
| Tốc độ học | `1e-4` |
| Seed | 42, 123, 2026 |
| Số lượt chạy theo thiết kế | 4 cấu hình × 3 seed = 12 |
| Tiêu chí chọn checkpoint | Độ chính xác kiểm định ID |

## 2. Bộ dữ liệu và cách phân chia

### 2.1. Camelyon17-WILDS

Camelyon17-WILDS gồm các vùng ảnh RGB mô bệnh học hạch bạch huyết kích thước 96 × 96 điểm ảnh. Bài toán phân loại nhị phân xác định sự hiện diện của mô ung thư ở vùng trung tâm 32 × 32 điểm ảnh. Metadata chứa mã bệnh viện, được sử dụng để phân nhóm trong Group DRO và đánh giá hiệu năng theo miền, không phải nhãn cần dự đoán.

Sự khác biệt về quy trình chuẩn bị tiêu bản, nhuộm màu và thiết bị thu nhận ảnh giữa các bệnh viện tạo ra bối cảnh dịch chuyển phân phối trong thực nghiệm.

### 2.2. Phân chia dữ liệu

| Split trong mã nguồn | Bệnh viện | Vai trò |
|---|---|---|
| `train` | H0, H3, H4 | Huấn luyện mô hình |
| `id_val` | H0, H3, H4 | Kiểm định ID và lựa chọn checkpoint |
| `val` | H1 | Kiểm định OOD |
| `test` | H2 | Kiểm tra OOD cuối cùng |

Dữ liệu huấn luyện và kiểm định ID đến từ cùng các bệnh viện nhưng thuộc các tập mẫu riêng biệt. H1 và H2 không tham gia cập nhật tham số mô hình. Q3 được đánh giá trên bốn bệnh viện kiểm định H0, H1, H3 và H4; H2 được giữ riêng để kiểm tra cuối cùng, không sử dụng khi lựa chọn checkpoint hoặc điều chỉnh siêu tham số.

Nếu thay đổi phiên bản bộ dữ liệu hoặc WILDS, cần kiểm tra lại cách phân chia và mã bệnh viện trong metadata.

## 3. Cấu trúc dự án

Cấu trúc các thành phần chính của quy trình huấn luyện và đánh giá:

```text
hoc-sau-camelyon17/
├── data/                  # Dữ liệu được chuẩn bị khi chạy
│   └── camelyon17_v1.0/
│       ├── metadata.csv
│       └── patches/
├── results/               # Thư mục đầu ra khi chạy cục bộ
├── dataset.py             # Tải dữ liệu, biến đổi ảnh, DataLoader
├── model.py               # Kiến trúc mô hình ResNet-18
├── train.py               # Huấn luyện ERM và Group DRO
├── evaluate.py            # Đánh giá tổng thể và theo bệnh viện
├── experiments.py         # Điều phối thực nghiệm và lưu checkpoint
├── analysis.py            # Tổng hợp Q1–Q3 và trực quan hóa
├── requirements.txt       # Các thư viện cần thiết
├── .gitignore             # Quy tắc loại trừ tệp khỏi Git
└── README.md              # Tài liệu mô tả dự án
```

`data/` và `results/` là các thư mục làm việc, không nhất thiết có sẵn khi tải mã nguồn. Thư mục kết quả có thể được thay đổi bằng tham số `--results-dir`.

### 3.1. Luồng thực hiện

```mermaid
flowchart TD
    A[experiments.py] --> B[dataset.py: Chuẩn bị dữ liệu]
    A --> C[model.py: Khởi tạo ResNet-18]
    B --> D[train.py: Huấn luyện ERM hoặc Group DRO]
    C --> D
    D --> E[evaluate.py: Kiểm định ID và OOD]
    E --> F[experiments.py: Lưu checkpoint và lịch sử]
    F --> G[Đánh giá checkpoint tốt nhất]
    G --> H[metrics.csv]
    H --> I[analysis.py: Phân tích Q1–Q3]
    F --> I
```

## 4. Mô tả các file Python

### 4.1. `dataset.py` – Quản lý dữ liệu

- Gọi `wilds.get_dataset(dataset="camelyon17")` để truy cập bộ chuẩn.
- Kiểm tra archive có sẵn, ưu tiên dữ liệu đã giải nén hoặc archive được chỉ định.
- Tạo bốn tập dữ liệu: `train`, `id_val`, `val`, `test`.
- Xây dựng DataLoader, lấy mã bệnh viện từ metadata và xác định số nhóm dữ liệu.
- Cung cấp `get_domain_stats()` để thống kê số mẫu, số mẫu có/không có mô ung thư và tỷ lệ mẫu dương tính theo tập dữ liệu và bệnh viện.

Phép biến đổi dùng khi đánh giá gồm đưa ảnh về kích thước 96 × 96, `ToTensor` và chuẩn hóa ImageNet. Khi bật tăng cường dữ liệu, chương trình bổ sung các phép biến đổi sau cho tập huấn luyện:

| Phép biến đổi | Chức năng |
|---|---|
| `RandomHorizontalFlip` | Lật ảnh theo chiều ngang |
| `RandomVerticalFlip` | Lật ảnh theo chiều dọc |
| `RandomRotation` | Xoay ảnh |
| `ColorJitter` | Thay đổi đặc điểm màu sắc |

Tập kiểm định và kiểm tra luôn sử dụng phép biến đổi cố định, không áp dụng tăng cường dữ liệu.

### 4.2. `model.py` – Xây dựng mô hình

Định nghĩa ResNet-18 với trọng số huấn luyện trước trên ImageNet (`ResNet18_Weights.DEFAULT`), thay lớp kết nối đầy đủ cuối cùng để tạo hai đầu ra cho bài toán phân loại nhị phân. Cùng một kiến trúc được sử dụng cho cả bốn cấu hình thực nghiệm. Lần khởi tạo đầu tiên có thể cần Internet để tải trọng số nếu chưa có trong bộ nhớ đệm.

### 4.3. `train.py` – Huấn luyện một epoch

**ERM:** Tính Cross Entropy trung bình trên các mẫu trong minibatch, thực hiện lan truyền ngược và cập nhật tham số mô hình.

**Group DRO:** Duy trì trọng số cho các nhóm bệnh viện thuộc tập huấn luyện, cập nhật trọng số bằng quy tắc nhân (multiplicative update) dựa trên mất mát từng nhóm. Hàm mục tiêu của minibatch sử dụng trọng số được chuẩn hóa trên những nhóm xuất hiện trong batch.

**Đặc điểm triển khai:** Group DRO được xấp xỉ theo minibatch (stochastic minibatch approximation), không phải phép tối ưu full-batch chính xác. Giá trị mất mát huấn luyện được ghi vào lịch sử là Cross Entropy trung bình theo mẫu, không phải giá trị hàm mục tiêu có trọng số của Group DRO. Nhờ đó, các đường mất mát được trình bày theo cùng loại chỉ số giữa hai phương pháp.

### 4.4. `evaluate.py` – Đánh giá mô hình

Tính Accuracy, AUROC, Cross Entropy Loss, số lượng mẫu, rủi ro và độ chính xác theo từng bệnh viện.

- `evaluate_validation_domains()`: tổng hợp H0, H3, H4 từ kiểm định ID và H1 từ kiểm định OOD; tính rủi ro trung bình theo miền, rủi ro miền xấu nhất, rủi ro lớn nhất trên miền đã quan sát/chưa quan sát và độ chính xác thấp nhất theo miền.
- `evaluate_all_hospitals()`: bổ sung H2 từ tập kiểm tra để phân tích hậu nghiệm trên cả năm bệnh viện; không sử dụng để chọn checkpoint.

Average Group Risk là trung bình cộng không trọng số của Cross Entropy risk từng bệnh viện. Worst-Domain Risk là rủi ro lớn nhất trong tập bệnh viện đang xét.

### 4.5. `experiments.py` – Điều phối thí nghiệm

Đây là tệp thực thi chính (entry point), điều phối toàn bộ quy trình từ chuẩn bị dữ liệu đến đánh giá và lưu kết quả:

1. Đọc tham số dòng lệnh: số epoch, batch size, learning rate, seed, cấu hình thực nghiệm và đường dẫn dữ liệu/đầu ra.
2. Thiết lập seed ngẫu nhiên.
3. Tạo DataLoader cho cấu hình cơ sở và cấu hình có tăng cường dữ liệu khi cần.
4. Khởi tạo ResNet-18, bộ tối ưu Adam và trọng số nhóm nếu dùng Group DRO.
5. Gọi hàm huấn luyện tương ứng trong `train.py`.
6. Đánh giá trên tập kiểm định ID và OOD sau mỗi epoch.
7. Chọn checkpoint `best.pth` theo độ chính xác kiểm định ID, không dùng tập kiểm tra H2.
8. Lưu `latest.pt` để tiếp tục huấn luyện và `history.json` để theo dõi diễn biến mất mát.
9. Đánh giá checkpoint tốt nhất trên các tập `id_val`, `val` và `test`.
10. Tính các chỉ số Q3 trên bốn bệnh viện kiểm định, thống kê bổ sung năm bệnh viện và cập nhật `metrics.csv`.

Tệp hỗ trợ `--resume` để tiếp tục huấn luyện từ checkpoint tương thích và `--evaluate-only` để đánh giá lại trọng số đã lưu mà không huấn luyện. Khi chạy lại cùng cấu hình và seed trong cùng thư mục đầu ra, các tệp tương ứng có thể bị cập nhật hoặc ghi đè.

### 4.6. `analysis.py` – Phân tích Q1–Q3 và trực quan hóa

Tệp này không huấn luyện lại mô hình. Chương trình đọc `metrics.csv` và các tệp `*_history.json` trong thư mục kết quả để thực hiện:

- **Q1:** tổng hợp độ chính xác ID/OOD và mức suy giảm tuyệt đối theo điểm phần trăm; vẽ diễn biến mất mát huấn luyện, kiểm định ID và kiểm định OOD theo từng cấu hình, với đường trung bình và vùng ±1 độ lệch chuẩn mẫu khi có đủ lịch sử.
- **Q2:** ghép cặp cùng seed giữa `erm` và `erm_aug`, đồng thời giữa `group_dro` và `group_dro_aug`; tính mức thay đổi độ chính xác OOD trung bình và thông báo số cặp seed hợp lệ.
- **Q3:** tổng hợp `avg_risk_val4`, `worst_risk_val4` và độ chính xác tại H0, H1, H3, H4; kiểm tra mức độ đầy đủ của dữ liệu theo cấu hình và seed. Không sử dụng rủi ro trên cả năm bệnh viện để thay thế chỉ số Q3 chính.
- Tạo hai tệp CSV tổng hợp và các biểu đồ PNG được liệt kê tại mục 5.2.

Chương trình kiểm tra cặp cấu hình/seed trùng lặp, chuyển các cột chỉ số cần thiết về kiểu số và cảnh báo dữ liệu Q3 thiếu. Giá trị thiếu không được diễn giải là rủi ro hoặc độ chính xác bằng 0. Các giá trị trung bình trên biểu đồ được tính từ dữ liệu hợp lệ của từng chỉ số; nếu thiếu một số lượt chạy, cần lưu ý khi so sánh. Tệp `metrics.csv` gốc không bị thay đổi.

AUROC, mất mát tổng hợp và rủi ro trên miền đã/chưa quan sát vẫn được lưu trong dữ liệu đầu ra của quá trình đánh giá; phiên bản `analysis.py` hiện tại không tự động tạo bảng tổng hợp riêng cho tất cả các chỉ số này.

### 4.7. `requirements.txt` và `.gitignore`

`requirements.txt` khai báo các thư viện cần thiết như PyTorch, Torchvision, WILDS, scikit-learn, NumPy, Pandas, Matplotlib và tqdm. `.gitignore` định nghĩa các tệp và thư mục không đưa vào quản lý phiên bản, chẳng hạn dữ liệu, checkpoint và tệp phát sinh khi chạy chương trình.

## 5. Các tệp đầu ra

### 5.1. Tệp do `experiments.py` tạo

| Tệp | Nội dung |
|---|---|
| `metrics.csv` | Các chỉ số đánh giá theo cấu hình và seed, gồm ID, OOD, test và rủi ro theo bệnh viện |
| `domain_stats.csv` | Thống kê số mẫu và tỷ lệ nhãn theo tập dữ liệu và bệnh viện |
| `{model}_seed{seed}_best.pth` | Trọng số mô hình tốt nhất theo độ chính xác kiểm định ID |
| `{model}_seed{seed}_latest.pt` | Trạng thái tiếp tục huấn luyện, gồm mô hình, bộ tối ưu, epoch, lịch sử, cấu hình và trọng số nhóm nếu có |
| `{model}_seed{seed}_history.json` | Lịch sử mất mát huấn luyện và các chỉ số kiểm định ID/OOD theo epoch |

### 5.2. Tệp do `analysis.py` tạo

| Tệp | Nội dung |
|---|---|
| `analysis_summary.csv` | Tổng hợp độ chính xác ID/OOD, mức suy giảm và rủi ro Q3 theo cấu hình |
| `q3_data_completeness.csv` | Kiểm tra sự đầy đủ của các chỉ số Q3 theo từng cấu hình và seed |
| `q1_id_ood_accuracy.png` | So sánh độ chính xác kiểm định ID và OOD |
| `q1_loss_curves.png` | Diễn biến mất mát của bốn cấu hình |
| `q2_augmentation_ood_delta.png` | Mức cải thiện độ chính xác OOD nhờ tăng cường dữ liệu |
| `q3_validation_risk.png` | So sánh rủi ro trung bình và rủi ro miền xấu nhất |
| `q3_validation_hospital_accuracy.png` | Độ chính xác tại bốn bệnh viện kiểm định |
| `q3_all5_posthoc_accuracy.png` | Phân tích bổ sung độ chính xác tại năm bệnh viện, gồm H2 |

Hai biểu đồ Q3 kiểm định được tạo khi có ít nhất một lượt chạy đầy đủ các chỉ số cần thiết. Biểu đồ năm bệnh viện yêu cầu các cột `acc_h0` đến `acc_h4`; biểu đồ mất mát cần các tệp lịch sử huấn luyện để hiển thị đường cong.

## 6. Cài đặt và thực thi

### 6.1. Môi trường và dữ liệu

Dự án sử dụng Python, PyTorch và WILDS, có thể chạy cục bộ hoặc trên Google Colab. GPU hỗ trợ CUDA được khuyến nghị để huấn luyện.

```bash
git clone https://github.com/K17A1MinhQuan/hoc-sau-camelyon17.git
cd hoc-sau-camelyon17
pip install -r requirements.txt
```

WILDS có thể tải dữ liệu khi cần hoặc sử dụng archive đã tải sẵn. Dữ liệu sau giải nén cần nằm trong `data/camelyon17_v1.0/`, chứa `metadata.csv` và `patches/`. Khi dùng archive riêng, truyền đường dẫn thông qua `--archive-path`.

### 6.2. Các lệnh thực thi chính

Huấn luyện toàn bộ bốn cấu hình:

```bash
python experiments.py --epochs 15 --batch-size 16 --seeds 42 123 2026 --runs erm erm_aug group_dro group_dro_aug --data-dir data --results-dir results/main
```

Có thể thay `--runs` và `--seeds` để chạy một phần thiết kế thực nghiệm. Khi dùng `--resume`, `--epochs` là tổng số epoch mục tiêu, không phải số epoch bổ sung. Cần sử dụng checkpoint `latest.pt` có cấu hình tương thích, không thay thế bằng `best.pth`.

Đánh giá lại checkpoint mà không huấn luyện:

```bash
python experiments.py --evaluate-only --checkpoint-dir results/main --results-dir results/re_evaluation --runs erm erm_aug group_dro group_dro_aug --seeds 42 123 2026 --data-dir data
```

Phân tích và tạo biểu đồ sau khi có dữ liệu đầu ra:

```bash
python analysis.py --results-dir results/main
```

`--results-dir` cần trỏ đến thư mục chứa `metrics.csv` và lịch sử huấn luyện tương ứng. Chạy lại cùng cấu hình và seed có thể cập nhật dòng chỉ số và ghi đè checkpoint cùng tên, do đó nên sử dụng thư mục riêng khi cần bảo toàn một lần thực nghiệm trước.

### 6.3. Đường dẫn trên Google Colab

| Thành phần | Đường dẫn sử dụng trong dự án |
|---|---|
| Mã nguồn | `/content/hoc-sau-camelyon17` |
| Thư mục dữ liệu | `/content/hoc-sau-camelyon17/data` |
| Archive trên Drive | `/content/drive/MyDrive/camelyon17_v1.0.tar.gz` |
| Thư mục đầu ra | `/content/drive/MyDrive/hoc-sau-results` |

Khi chạy trên Colab, kết nối Google Drive trước khi sử dụng đường dẫn trên Drive và thay các tham số đường dẫn trong lệnh tương ứng. Nếu dữ liệu đã được giải nén đầy đủ, không cần truyền `--archive-path`.

## 7. Phương pháp phân tích Q1–Q3

### 7.1. Q1 – Mức suy giảm hiệu năng do dịch chuyển phân phối

So sánh tập kiểm định ID (H0, H3, H4) với tập kiểm định OOD (H1) của cùng cấu hình. Khi Accuracy được biểu diễn trong khoảng từ 0 đến 1, các chỉ số so sánh được xác định như sau:

- Mức suy giảm tuyệt đối (điểm phần trăm): `(Accuracy_ID - Accuracy_OOD) × 100`.
- Mức suy giảm tương đối (%): `(Accuracy_ID - Accuracy_OOD) / Accuracy_ID × 100`, với `Accuracy_ID > 0`.
- Chênh lệch AUROC: `AUROC_ID - AUROC_OOD`.
- Mức thay đổi mất mát: `Loss_OOD - Loss_ID`.

Chênh lệch dương của Accuracy hoặc AUROC biểu thị hiệu năng thấp hơn trên OOD; chênh lệch mất mát dương biểu thị mất mát tăng trên OOD. Phiên bản `analysis.py` hiện tại tự động tổng hợp mức suy giảm độ chính xác tuyệt đối và vẽ đường mất mát theo epoch. Mức suy giảm tương đối và chênh lệch AUROC/Loss là các phép phân tích bổ sung có thể tính từ các chỉ số đã lưu.

Biểu đồ mất mát gồm bốn ô tương ứng với bốn cấu hình, mỗi ô thể hiện mất mát huấn luyện, kiểm định ID và kiểm định OOD. Vùng mờ thể hiện ±1 độ lệch chuẩn mẫu giữa các lần chạy khi có đủ lịch sử, không phải khoảng tin cậy thống kê. Sự chênh lệch ID–OOD phản ánh kết quả dưới điều kiện phân chia theo miền, không mặc nhiên chứng minh dịch chuyển miền là nguyên nhân duy nhất.

### 7.2. Q2 – Hiệu quả của tăng cường dữ liệu

So sánh các cấu hình có và không tăng cường dữ liệu trong cùng phương pháp tối ưu:

- `erm` và `erm_aug`.
- `group_dro` và `group_dro_aug`.

Các lần chạy được ghép cặp theo cùng seed. Mức thay đổi độ chính xác OOD tính bằng điểm phần trăm:

`Delta = (Accuracy_OOD_aug - Accuracy_OOD_base) × 100`

Chương trình lấy trung bình mức thay đổi của các cặp hợp lệ và thông báo số cặp được sử dụng. Delta dương thể hiện độ chính xác OOD tăng. Khi phân tích bổ sung AUROC hoặc Loss từ dữ liệu đã lưu, sử dụng `Metric_aug - Metric_base`: với AUROC, giá trị dương thường tốt hơn; với Loss, giá trị âm thường tốt hơn. Tăng cường dữ liệu chỉ được bật ở tập huấn luyện, còn tập kiểm định và kiểm tra giữ nguyên phép biến đổi cố định.

### 7.3. Q3 – Rủi ro trung bình và rủi ro miền xấu nhất

So sánh ERM với Group DRO trong hai điều kiện có và không tăng cường dữ liệu. Gọi `R_Hi` là Cross Entropy trung bình trên các mẫu đánh giá tại bệnh viện Hi.

| Chỉ số | Cách xác định trên các miền kiểm định |
|---|---|
| Average Group Risk | `(R_H0 + R_H1 + R_H3 + R_H4) / 4` |
| Worst-Domain Risk | `max(R_H0, R_H1, R_H3, R_H4)` |
| Worst seen risk | `max(R_H0, R_H3, R_H4)` |
| Worst unseen validation risk | `R_H1` |
| Accuracy/risk theo bệnh viện | Tính riêng trên từng bệnh viện |

Rủi ro trung bình theo miền khi đánh giá có trọng số bằng nhau giữa các bệnh viện, khác với mục tiêu ERM tính trung bình theo mẫu huấn luyện. Group DRO điều chỉnh trọng số trên các nhóm huấn luyện, không trực tiếp tối ưu trên H1 hoặc H2.

Hai chỉ số chính dùng trong biểu đồ Q3 là `avg_risk_val4` và `worst_risk_val4`. Các chỉ số rủi ro theo miền đã/chưa quan sát được lưu để phân tích bổ sung. H2 thuộc tập kiểm tra cuối cùng; `avg_risk_all5_posthoc` và `worst_risk_all5_posthoc` chỉ phục vụ phân tích hậu nghiệm trên cả năm bệnh viện, không thay thế Q3 kiểm định và không dùng để lựa chọn mô hình.

## 8. Quy tắc đánh giá công bằng

1. Sử dụng cách phân chia chính thức của WILDS, giữ nguyên mã bệnh viện trong metadata và không trộn các tập dữ liệu.
2. Chọn checkpoint theo độ chính xác kiểm định ID; không sử dụng H2 để lựa chọn checkpoint hoặc điều chỉnh siêu tham số.
3. Giữ nhất quán kiến trúc, bộ tối ưu, tốc độ học, batch size và số epoch giữa các cấu hình, ngoại trừ phương pháp tối ưu và tăng cường dữ liệu đang được khảo sát.
4. Chỉ áp dụng tăng cường dữ liệu trên tập huấn luyện; sử dụng phép biến đổi cố định trên tập kiểm định và kiểm tra.
5. So sánh các cấu hình theo cùng tập seed, ghép cặp seed khi đánh giá tăng cường dữ liệu; khi tổng hợp thực nghiệm, trình bày trung bình, độ lệch chuẩn và số lần chạy hợp lệ. Các chỉ số bổ sung chưa được `analysis.py` tổng hợp tự động có thể tính riêng từ dữ liệu đã lưu.
6. Ghi rõ Group DRO được triển khai theo xấp xỉ minibatch; phân biệt mất mát trung bình theo mẫu được ghi trong lịch sử với hàm mục tiêu Group DRO.
7. Lưu cấu hình huấn luyện, phiên bản thư viện và các tệp đầu ra tương ứng để hỗ trợ tái lập thực nghiệm.
8. Phân biệt đánh giá Q3 trên bốn bệnh viện kiểm định với thống kê hậu nghiệm trên năm bệnh viện; kiểm tra độ đầy đủ dữ liệu trước khi so sánh.

## 9. Tài liệu tham khảo

1. Koh et al. (2021). *WILDS: A Benchmark of in-the-Wild Distribution Shifts*. ICML. https://proceedings.mlr.press/v139/koh21a.html
2. Gulrajani & Lopez-Paz (2021). *In Search of Lost Domain Generalization*. ICLR. https://arxiv.org/abs/2007.01434
3. Sagawa et al. (2020). *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization*. ICLR. https://arxiv.org/abs/1911.08731
4. Shorten & Khoshgoftaar (2019). *A Survey on Image Data Augmentation for Deep Learning*. Journal of Big Data. https://doi.org/10.1186/s40537-019-0197-0
5. Miller et al. (2021). *Accuracy on the Line: On the Strong Correlation Between Out-of-Distribution and In-Distribution Generalization*. ICML. https://proceedings.mlr.press/v139/miller21b.html
6. Gao et al. (2023). *Out-of-Domain Robustness via Targeted Augmentations*. ICML. https://proceedings.mlr.press/v202/gao23g.html

Tài liệu kỹ thuật: [WILDS](https://wilds.stanford.edu/), [mã nguồn WILDS](https://github.com/p-lambda/wilds), [PyTorch](https://pytorch.org/docs/stable/index.html), [Torchvision](https://pytorch.org/vision/stable/index.html).
