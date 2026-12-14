# Phát hiện và Nhận diện Biển số Xe từ Ảnh và Video

Dự án xây dựng hệ thống tự động phát hiện vị trí biển số và nhận diện chuỗi ký tự biển số xe trên cả **ảnh tĩnh** lẫn **video**, đáp ứng đồng thời nhiều biển số trong cùng một khung hình, hỗ trợ cả **biển số một dòng** và **biển số hai dòng** trong điều kiện góc chụp nghiêng hoặc chiếu sáng không đồng đều.

Toàn bộ kho mã nguồn được tổ chức theo nguyên tắc **tách biệt hoàn toàn giữa nghiên cứu – huấn luyện và suy luận nhận diện**:
- Khối dữ liệu, phân tích và huấn luyện (`dataset/`, `notebook/`, `training/`) đảm nhận việc làm sạch dữ liệu, chống rò rỉ giữa các tập, tăng cường ảnh, huấn luyện và đối sánh các kiến trúc mô hình.
- Khối suy luận nhận diện (`backend/`, `frontend/`) chỉ nạp trực tiếp **ba tệp trọng số đã huấn luyện sẵn** để xử lý ảnh/video và hiển thị kết quả trực quan, hoàn toàn độc lập với mã nguồn cũng như thư viện huấn luyện.

![Kiến trúc tổng thể luồng nhận diện](results/architecture.png)

---

## 1. Luồng xử lý nhận diện (5 giai đoạn)

Mỗi ảnh hoặc khung hình video đi qua chuỗi 5 bước xử lý tuần tự:

1. **Phát hiện vùng biển số (YOLO11 — Giai đoạn YOLO1):**
   Định vị tất cả các vùng chứa biển số (`license_plate`) trong khung hình với ngưỡng tin cậy mặc định `0.30`, sắp xếp thứ tự vùng phát hiện ổn định từ trên xuống dưới, từ trái sang phải.
2. **Cắt vùng biển số, khử nhiễu và tăng cường tương phản cục bộ:**
   - Vùng biển số được cắt kèm biên đệm `3%` để tránh mất nét rìa ký tự, sau đó lọc nhiễu bảo toàn biên bằng **Bilateral Filter** và cân bằng tương phản cục bộ bằng **CLAHE** trên kênh độ sáng (`L` trong không gian màu LAB) nhằm giảm ảnh hưởng của bóng râm hoặc ánh sáng gắt.
   - Song song đó, hệ thống ước lượng khung tứ giác bám sát viền biển nghiêng (dựa trên đường viền tứ giác lồi hợp lệ hoặc hướng trải dài của hàng ký tự) chỉ dành riêng cho bước vẽ khung hiển thị, giữ nguyên vùng cắt gốc cho bước đọc ký tự.
3. **Phát hiện vùng ký tự (YOLO11 — Giai đoạn YOLO2):**
   Trên từng ảnh biển số đã tăng cường, mô hình YOLO11 thứ hai phát hiện các khung bao ký tự đơn lẻ gộp chung một lớp `char_num` (ngưỡng tin cậy `0.25`, loại bỏ khung trùng bằng NMS bất khả tri lớp với `IoU = 0.4`, tối đa `16` ký tự trên mỗi biển).
4. **Chuẩn hóa hình thái và phân loại ký tự 32 lớp (ResNet50):**
   - Mỗi ảnh cắt ký tự (đệm biên `2%`) được chuyển sang ảnh xám (grayscale), đặt vào khung vuông nền sáng để giữ nguyên tỉ lệ chữ, co giãn về kích thước `128 × 128` và chuẩn hóa theo thống kê tập huấn luyện (`mean = 0.7520`, `std = 0.2864`).
   - Mạng **ResNet50** (kết hợp tầng chiếu đặc trưng `Conv 1×1 → BatchNorm → ReLU → Global Average Pooling 256 chiều` và đầu phân loại `LayerNorm → Linear → ReLU → Dropout → Linear`) dự đoán nhãn ký tự cùng xác suất tương ứng trên bảng **32 lớp chuẩn**: `0–9` và 22 chữ cái Latin (`A, B, C, D, E, F, G, H, K, L, M, N, P, Q, R, S, T, U, V, X, Y, Z` — loại trừ các chữ không dùng hoặc dễ gây nhập nhằng quy chuẩn như `I, J, O, W`).
5. **Tái cấu trúc hình học chuỗi biển số và gom nhóm theo thời gian:**
   - **Tách dòng thích nghi độ nghiêng:** Hệ thống ước lượng độ dốc đường cơ sở (baseline) từ tọa độ tâm các ký tự lân cận để không tách nhầm biển một dòng bị chụp nghiêng. Khi khoảng hở chiếu vuông góc giữa hai tầng ký tự vượt `0.55` lần chiều cao trung vị ký tự, biển số được tách thành hai dòng (hàng trên trước, hàng dưới sau), mỗi dòng sắp xếp từ trái sang phải. Hệ thống giữ trung thực kết quả nhận diện của mô hình, không tự chèn dấu gạch ngang hay dấu chấm giả tạo.
   - **Điểm tin cậy kết hợp:** Độ tin cậy toàn biển được tính bằng tích độ tin cậy phát hiện vùng biển và trung bình xác suất phân loại của các ký tự trên biển đó.
   - **Hợp nhất trên video:** Video được lấy mẫu định kỳ (mặc định `5` khung hình/giây). Các lần xuất hiện có cùng chuỗi ký tự (từ 5 ký tự trở lên) được gom vào một bản ghi duy nhất, lưu đầy đủ các khoảng thời gian xuất hiện (`start` – `end`) và tự động giữ lại ảnh cắt cùng tọa độ khung ở thời điểm có độ tin cậy cao nhất.

---

## 2. Dữ liệu và quy trình chuẩn bị chống rò rỉ

Bài toán được chia thành ba nhiệm vụ dữ liệu riêng biệt (phát hiện biển số, phát hiện vùng ký tự, và phân loại ký tự 32 lớp), tổng hợp từ 5 nguồn dữ liệu công khai:

| Nguồn dữ liệu | Vai trò trong đề tài |
| --- | --- |
| **Global v13 — License Plate Recognition** | Huấn luyện và đánh giá mô hình phát hiện biển số (**YOLO1**). |
| **Roboflow OCR v1 — Licence Plate VN** | Huấn luyện và đánh giá mô hình phát hiện vùng ký tự (**YOLO2**, gộp nhãn về lớp `char_num`); đồng thời trích xuất ảnh ký tự cho bài toán phân loại. |
| **Winter2897 — YOLO OCR Dataset** | Bổ sung ảnh cắt ký tự có nhãn cho tập dữ liệu phân loại ký tự. |
| **CCPD2019 — Chinese City Parking Dataset** | Giải mã nhãn từ tên tệp, định vị và trích xuất các chữ số và chữ cái Latin thuộc đúng bảng 32 lớp (loại bỏ toàn bộ ký tự Hán và nhãn ngoài phạm vi). |
| **Capstone Team 3 — Plate Character Classification v1** | Nguồn độc lập dùng riêng để kiểm tra khả năng tổng quát hóa của mô hình phân loại ký tự sau khi lọc 32 lớp và khử ảnh gần trùng. |

### Phân chia bộ dữ liệu phân loại ký tự (32 lớp)

| Tập dữ liệu | Quy mô và nguyên tắc xây dựng |
| --- | --- |
| **Tập huấn luyện (Train)** | `160.000` ảnh gốc + `160.000` ảnh tăng cường (`5.000` ảnh gốc + `5.000` ảnh tăng cường/lớp × `32` lớp) tổng hợp từ Roboflow OCR v1, Winter2897 và CCPD2019. |
| **Tập xác thực (Validation)** | `32.000` ảnh (`1.000` ảnh/lớp × `32` lớp) tách theo nhóm ảnh nguồn, không giao với tập huấn luyện. |
| **Tập kiểm tra độc lập (Test — Capstone)** | `10.620` ảnh từ nguồn Capstone Team 3 hoàn toàn tách biệt với nguồn huấn luyện. |
| **Tập kiểm tra phần dư (Test — Phần dư)** | `15.517` ảnh từ phần dữ liệu còn lại chưa dùng của 3 nguồn gộp (tối đa `500` ảnh/lớp; riêng lớp `Q` gồm `17` ảnh hợp lệ), đã loại bỏ mọi nhóm ảnh nguồn từng xuất hiện ở tập huấn luyện và xác thực. |

Trước khi đưa vào huấn luyện phân loại, dữ liệu ký tự được tăng cường thêm các biến đổi thực tế (xoay nghiêng nhẹ `4–6°`, giảm điểm ảnh, thêm nhiễu quang học) để tăng độ bền vững với ảnh biển số ngoài thực địa. Chi tiết nguồn dữ liệu và bảng ánh xạ 32 lớp xem thêm tại [dataset/Dataset.md](dataset/Dataset.md) và [docs/training-dataset-metadata.json](docs/training-dataset-metadata.json).

---

## 3. Thực nghiệm và đối sánh mô hình

Ngoài hai mô hình phát hiện vùng biển số và vùng ký tự bằng **YOLO11**, dự án thực hiện khảo sát và đối sánh có hệ thống nhiều hướng phân loại ký tự 32 lớp:

- **Nhóm kiến trúc học sâu phân loại đầu-cuối:** `ResNet50`, `HRNet` (lược bỏ CBAM), `Swin Transformer (Swin-T)` và `Vision Transformer (ViT-Small, patch 16)`.
- **Nhóm kết hợp trích xuất đặc trưng sâu và học máy cổ điển:** Trích xuất vector đặc trưng `256` chiều từ nhánh chiếu của `ResNet50`, sau đó huấn luyện và đánh giá với `Linear SVM`, `Logistic Regression` và `XGBoost`.

Toàn bộ đường cong hội tụ, ma trận nhầm lẫn trên tập kiểm tra và biểu đồ so sánh đa tiêu chí (**Macro-F1**, **thời gian suy luận**, **dung lượng mô hình**, **chi phí tối ưu**) được lưu trữ đầy đủ trong thư mục `results/`. Mô hình **ResNet50** (`best_model.pth`) được chọn làm trọng số chính thức cho luồng nhận diện nhờ sự cân bằng tốt giữa độ chính xác nhận dạng, tốc độ xử lý trên CPU và tính gọn nhẹ khi vận hành.

---

## 4. Cấu trúc toàn bộ Repository

```text
├── dataset/
│   └── Dataset.md                        # Đặc tả chi tiết 5 nguồn dữ liệu và chiến lược chia tập
│
├── notebook/
│   ├── EDA & Preprocessing/              # Notebook khảo sát, làm sạch, khử trùng lặp và đóng gói dữ liệu
│   │   ├── README.md                     # Hướng dẫn tra cứu từng notebook chuẩn bị dữ liệu YOLO1, YOLO2, OCR
│   │   ├── Phan_tich_va_chuan_bi_du_lieu_bien_so.ipynb
│   │   ├── Phan_tich_va_chuan_bi_YOLO2.ipynb
│   │   ├── OCR_Xu_ly_Ban_04_Test_Capstone.ipynb
│   │   ├── OCR_Xem_va_Nap_Ban_04_Test_Capstone.ipynb
│   │   ├── OCR_Bach_Qua_trinh_xu_ly_Ban_01.ipynb
│   │   └── OCR_Bach_Ban_01_Xem_va_Nap.ipynb
│   └── Training/                         # Notebook gốc ghi lại quá trình tăng cường dữ liệu và huấn luyện
│       ├── agumentation.ipynb
│       ├── plate-detection.ipynb
│       ├── char-num-detection.ipynb
│       ├── resnet-basic.ipynb
│       ├── resnet-and-linearSVM-XGBoost-Logistic Regression.ipynb
│       ├── hrnet-basic-for-ocr.ipynb
│       ├── swin-for-ocr.ipynb
│       └── vit-16patch-small.ipynb
│
├── training/                             # Mã nguồn huấn luyện tách biệt hoàn toàn với khối nhận diện
│   ├── scripts/                          # Kịch bản Python huấn luyện YOLO11, ResNet50, HRNet, Swin-T, ViT
│   ├── artifacts/
│   │   └── linear_svm.joblib             # Trọng số nhánh thực nghiệm trích đặc trưng ResNet50 + Linear SVM
│   ├── inspect_models.py                 # Công cụ kiểm tra cấu trúc tensor và thông số từ checkpoint gốc
│   └── requirements-train.txt            # Danh mục thư viện phục vụ riêng cho môi trường huấn luyện
│
├── backend/                              # Khối suy luận nhận diện (chỉ nạp tệp trọng số đã huấn luyện sẵn)
│   ├── models/
│   │   ├── plate_detector.pt             # Trọng số YOLO11 phát hiện vùng biển số (Git LFS)
│   │   ├── character_detector.pt         # Trọng số YOLO11 phát hiện vùng ký tự (Git LFS)
│   │   └── resnet_training/
│   │       └── best_model.pth            # Trọng số ResNet50 phân loại 32 lớp ký tự (Git LFS)
│   ├── src/
│   │   ├── pipeline.py                   # Điều phối luồng nhận diện chung cho ảnh và video
│   │   ├── preprocessing.py              # Đọc ảnh, lọc Bilateral + CLAHE, ước lượng khung tứ giác biển số
│   │   ├── classifier.py                 # Kiến trúc ResNet50 1 kênh xám 128×128 và suy luận theo lô
│   │   ├── plate_assembly.py             # Thuật toán bù góc nghiêng, tách biển 1–2 dòng và gom nhóm video
│   │   ├── prediction_log.py             # Xuất biên bản kết quả nhận diện định dạng JSON chuẩn hóa
│   │   ├── model_config.json             # Bảng 32 nhãn ký tự, hằng số chuẩn hóa mean/std và thông số mô hình
│   │   ├── config.py                     # Đường dẫn trọng số và các ngưỡng tin cậy mặc định
│   │   ├── errors.py                     # Xử lý ngoại lệ và tín hiệu hủy tác vụ
│   │   └── main.py                       # Điều phối hàng đợi xử lý ảnh/video và kết nối giao diện
│   ├── test/
│   │   ├── test_pipeline.py              # Kiểm thử thuật toán ghép dòng, khung nghiêng, gom video và ranh giới mô-đun
│   │   ├── test_model_regression.py      # Kiểm thử hồi quy trực tiếp bằng trọng số thật trên ảnh mẫu chuẩn
│   │   ├── test_prediction_log.py        # Kiểm thử cấu trúc biên bản kết quả nhận diện JSON
│   │   └── smoke_models.py               # Kiểm tra khả năng nạp nghiêm ngặt 3 trọng số và chạy luồng ảnh/video
│   ├── requirements.txt                  # Thư viện tối giản chỉ phục vụ suy luận nhận diện
│   └── requirements-dev.txt              # Thư viện chạy bộ kiểm thử tự động
│
├── frontend/                             # Giao diện trực quan quan sát kết quả nhận diện
│   ├── index.html                        # Bố cục chọn ảnh/video, bảng danh sách biển số và chi tiết từng ký tự
│   ├── app.js                            # Vẽ khung đa giác bám biển, tua video theo mốc xuất hiện, xuất CSV/JSON
│   ├── styles.css                        # Định dạng hiển thị trực quan
│   └── assets/                           # Biểu tượng ứng dụng
│
├── results/                              # Toàn bộ biểu đồ huấn luyện, ma trận nhầm lẫn và ảnh minh họa kết quả
│
├── samples/                              # Bộ dữ liệu mẫu dùng để đối chiếu và kiểm thử hồi quy nhanh
│   ├── README.md                         # Mô tả nguồn ảnh mẫu và chuỗi ký tự chuẩn mong đợi
│   └── images/
│       ├── motorbike_59U1_99271.jpg      # Ảnh mẫu biển xe máy 2 dòng -> chuỗi chuẩn: "59U1 99271"
│       └── car_36A_38587.png             # Ảnh mẫu biển ô tô 1 dòng   -> chuỗi chuẩn: "36A38587"
│
└── docs/                                 # Tài liệu kỹ thuật chuyên sâu của dự án
    ├── technical.md                      # Mô tả chi tiết luồng xử lý, giới hạn đầu vào và định dạng dữ liệu đầu ra
    ├── ocr-fix.md                        # Biên bản đối chiếu kiến trúc suy luận ResNet50 với notebook huấn luyện
    ├── confidence-and-outline.md         # Công thức độ tin cậy và thuật toán ước lượng khung tứ giác bám biển
    └── training-dataset-metadata.json    # Thông số 32 lớp ký tự và kích thước ảnh của bộ dữ liệu huấn luyện
```

---

## 5. Sử dụng và kiểm chứng mô hình trên máy cá nhân

### Yêu cầu cơ bản

- **Python 3.12 hoặc 3.13 (64-bit)**.
<<<<<<< HEAD
- **Git và Git LFS** để tải các file trọng số mô hình.

### Tải các file trọng số mô hình
Di chuyển đến thư mục gốc chứa dự án:
```powershell
cd car-plate-detection-and-recognition
```

Tại thư mục gốc của dự án, mở Terminal và thực hiện:

```powershell
.\download_model.cmd
```

Lệnh này tự động tải 3 file trọng số cần thiết từ GitHub và đặt vào đúng thư mục tương ứng trong dự án.

### Khởi tạo môi trường và chạy chương trình (Windows)

Sau khi tải đầy đủ các file trọng số, thực hiện tại thư mục gốc của dự án:

```powershell
=======
- **Git LFS** để tải đầy đủ 3 tệp trọng số thật trong `backend/models/` (không phải tệp con trỏ dung lượng vài trăm byte):

```bash
git lfs install
git lfs pull
```
### Tải các file trọng số cần thiết để chạy Web.
```powershell
git clone https://github.com/nguyengiathanh1203/car-plate-detection-and-recognition.git
```
### Khởi tạo môi trường và chạy chương trình (Windows)

Tại thư mục gốc của dự án:


```powershell
cd car-plate-detection-and-recognition
>>>>>>> dac7c0c64b1271fdfc514ba35cc868a1b6df97f1
.\setup.cmd
.\run.cmd
```

- `setup.cmd` tự động tạo môi trường ảo `.venv` và cài đặt đúng nhóm thư viện suy luận tối giản trong `backend/requirements.txt`.
- `run.cmd` khởi chạy chương trình để chọn ảnh hoặc video, quan sát vùng biển số được phát hiện, ảnh cắt từng ký tự kèm độ tin cậy, tua video theo từng khoảng thời gian biển số xuất hiện và xuất bảng kết quả ra tệp CSV hoặc JSON.

### Chạy bộ kiểm thử tự động

Để kiểm chứng toàn bộ thuật toán ghép biển 1–2 dòng, ước lượng khung nghiêng, tính toàn vẹn ranh giới tách biệt `training/` – `backend/` và độ chính xác hồi quy trên trọng số thật với hai ảnh mẫu trong `samples/images/`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest backend\test -q
.\.venv\Scripts\python.exe -m backend.test.smoke_models
```

---

## 6. Tài liệu tra cứu nhanh trong Repo

- **Nguồn gốc và cách chia dữ liệu:** [dataset/Dataset.md](dataset/Dataset.md)
- **Hướng dẫn đọc các notebook phân tích & làm sạch dữ liệu:** [notebook/EDA & Preprocessing/README.md](notebook/EDA%20&%20Preprocessing/README.md)
- **Chi tiết kỹ thuật luồng xử lý ảnh/video:** [docs/technical.md](docs/technical.md)
- **Đối chiếu khớp kiến trúc suy luận và huấn luyện ResNet50:** [docs/ocr-fix.md](docs/ocr-fix.md)
- **Thuật toán bám khung biển số nghiêng và tính điểm tin cậy:** [docs/confidence-and-outline.md](docs/confidence-and-outline.md)
- **Bộ ảnh mẫu kiểm tra hồi quy:** [samples/README.md](samples/README.md)
