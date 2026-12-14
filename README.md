# Phát hiện và nhận diện biển số xe

Ứng dụng web nhận diện biển số xe từ ảnh và video. Frontend HTML/CSS/JavaScript và backend FastAPI được phục vụ cùng một địa chỉ; pipeline dùng YOLO để phát hiện biển số và ký tự, sau đó dùng ResNet50 để phân loại ký tự.

## Chức năng

- Tải ảnh hoặc video lên để nhận diện.
- Hiển thị ảnh kết quả, vùng biển số được cắt, ký tự và chuỗi biển số.
- Với video, gộp các kết quả có cùng chuỗi và ghi nhận khoảng thời gian xuất hiện.
- Theo dõi tiến độ, hủy tác vụ, tải kết quả và xuất danh sách biển số ra CSV.

## Cấu trúc dự án

```text
backend/
  src/
    main.py               API FastAPI, quản lý tác vụ và phục vụ giao diện
    pipeline.py           Pipeline xử lý ảnh/video bằng các mô hình
    classifier.py         Nạp ResNet50 và phân loại ký tự
    preprocessing.py      Đọc, cắt và tiền xử lý ảnh
    plate_assembly.py     Sắp xếp ký tự và ghép kết quả biển số
    prediction_log.py     Ghi nhận và gom kết quả nhận diện
    config.py             Đường dẫn và cấu hình runtime
    model_config.json     Nhãn và metadata của bộ phân loại ký tự
    errors.py             Định nghĩa lỗi của ứng dụng
  models/
    plate_detector.pt     Trọng số YOLO phát hiện biển số
    character_detector.pt  Trọng số YOLO phát hiện ký tự
    resnet_training/
      best_model.pth      Trọng số ResNet50 phân loại ký tự
  test/                   Kiểm thử pipeline, mô hình và nhật ký
  requirements.txt        Dependencies chạy ứng dụng
  requirements-dev.txt    Dependencies phát triển và kiểm thử
frontend/
  index.html              Giao diện người dùng
  styles.css              Kiểu hiển thị giao diện
  app.js                  Tương tác người dùng và gọi API
  assets/                 Tài nguyên giao diện
dataset/
  Dataset.md              Liên kết dữ liệu huấn luyện
docs/                     Tài liệu kỹ thuật và ghi chú đồ án
notebook/                 Notebook phân tích và huấn luyện mô hình
results/                  Biểu đồ, ma trận nhầm lẫn và ảnh minh họa
samples/
  images/                 Ảnh kiểm tra mẫu
```

Các trọng số cần có để chạy pipeline:

```text
backend/models/plate_detector.pt
backend/models/character_detector.pt
backend/models/resnet_training/best_model.pth
```

## Yêu cầu

- Windows, macOS hoặc Linux.
- Python 3.12 (64-bit) được khuyến nghị.
- Kết nối Internet để cài đặt các thư viện trong lần chạy đầu tiên.
- GPU không bắt buộc; cấu hình mặc định hỗ trợ chạy bằng CPU.

## Cài đặt và khởi chạy

Mở PowerShell (Windows) hoặc Terminal (macOS/Linux) tại thư mục gốc của dự án, sau đó tạo môi trường ảo và cài đặt dependencies:

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Cài đặt dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

Khởi động ứng dụng từ thư mục gốc:

```bash
python -m uvicorn src.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Mở **http://127.0.0.1:8000** trên trình duyệt. Giữ cửa sổ terminal đang chạy trong khi sử dụng ứng dụng; nhấn `Ctrl+C` để dừng máy chủ. Lần nhận diện đầu tiên có thể mất thêm thời gian để nạp mô hình.

Không cần chạy frontend bằng một máy chủ riêng hoặc cài Node.js. Backend tự phục vụ giao diện và API.

### Chạy bằng Docker

```bash
docker compose up --build
```

Mở **http://localhost:8000**. Dừng container bằng `docker compose down`; dữ liệu tạm trong `.runtime` được lưu ở Docker volume `license_plate_runtime`.

## Sử dụng

1. Chọn chế độ **Ảnh** hoặc **Video**.
2. Chọn tệp và bấm **Bắt đầu nhận diện**.
3. Chọn một kết quả để xem ảnh cắt và thông tin ký tự/biển số.
4. Tải ảnh hoặc video kết quả; với danh sách biển số, có thể xuất CSV.

Ảnh hỗ trợ JPG, JPEG, PNG, WEBP và BMP. Video hỗ trợ MP4, MOV, AVI, MKV và WEBM. Giới hạn mặc định là 200 MB mỗi tệp và 600 giây cho video.

Ảnh mẫu và chuỗi mong đợi được mô tả trong [samples/README.md](samples/README.md). Đây là dữ liệu kiểm tra hồi quy, không đại diện cho độ chính xác trên toàn bộ tập dữ liệu.

## Nguồn dữ liệu

YOLO1 và YOLO2 dưới đây là tên các giai đoạn phát hiện trong đề tài: YOLO1 phát hiện biển số, YOLO2 phát hiện vùng ký tự.

| Nguồn | Mục đích sử dụng |
| --- | --- |
| [Global v13 — License Plate Recognition](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e) | Huấn luyện và đánh giá YOLO1. Dữ liệu được xử lý riêng, dựa trên cách chia train/validation/test của nguồn gốc. |
| [Roboflow OCR v1 — Licence Plate VN](https://universe.roboflow.com/licence-plate-vn/ocr-stypd) | Huấn luyện và đánh giá YOLO2; các nhãn vùng ký tự được gộp thành lớp `char_num`. Ảnh ký tự cắt theo nhãn gốc cũng được dùng cho OCR. |
| [Winter2897 — YOLO OCR dataset](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md) | Bổ sung ảnh ký tự có nhãn cho dữ liệu huấn luyện OCR. |
| [CCPD2019 — Chinese City Parking Dataset](https://github.com/detectRecog/CCPD) | Bổ sung dữ liệu OCR bằng cách giải mã thông tin biển số từ tên ảnh; chỉ giữ các ký tự thuộc 32 lớp chữ số/chữ cái Latin. |
| [Capstone Team 3 — Plate Character Classification v1](https://universe.roboflow.com/capstone-team-3/plate-character-classification/dataset/1) | Tập kiểm tra OCR riêng sau khi lọc theo 32 lớp và xử lý ảnh gần trùng; gồm 10.620 ảnh. |

### Phân chia dữ liệu OCR

| Tập | Nguồn và số lượng |
| --- | --- |
| Train | Roboflow OCR v1, Winter2897 và CCPD2019; 5.000 ảnh/lớp × 32 lớp = 160.000 ảnh. |
| Validation | Roboflow OCR v1, Winter2897 và CCPD2019; 1.000 ảnh/lớp × 32 lớp = 32.000 ảnh. |
| Test — Capstone | Capstone Team 3 v1; 10.620 ảnh sau xử lý. |
| Test — phần dư | Dữ liệu còn lại từ Roboflow OCR v1, Winter2897 và CCPD2019; tối đa 500 ảnh/lớp, lớp Q có 17 ảnh hợp lệ, tổng cộng 15.517 ảnh. |

Hai tập test được đánh giá riêng: Capstone là nguồn độc lập, còn tập phần dư đến từ các nguồn dùng để xây dựng train/validation. Việc chọn mẫu theo nhóm ảnh nguồn và kiểm tra phần giao giữa các tập nhằm hạn chế rò rỉ dữ liệu. Các đường dẫn trên trỏ đến nguồn dữ liệu gốc; thư mục `dataset/` trong repository hiện chưa chứa dữ liệu tải về. Metadata nhãn và cấu hình ảnh có trong [docs/training-dataset-metadata.json](docs/training-dataset-metadata.json). Khi phân phối dữ liệu, cần tuân thủ điều khoản sử dụng của từng nguồn.

### Dữ liệu sau khi qua tăng cường.
Dữ liệu được tăng cường, thêm nhiễu ảnh như giảm pixel, nghiêng khoảng 4-6 đọ so với ảnh gốc,... sau đó được lưu lại dưới dạng file .npy trên kaggle [Training data for ocr](https://www.kaggle.com/datasets/giathnhnguyn1203/hrnet-data-for-train)

## Kiểm tra API và chạy tests

Khi máy chủ đang chạy:

- `GET /api/health` — kiểm tra trạng thái mô hình và giới hạn xử lý.
- `POST /api/jobs` — gửi ảnh/video để nhận diện.
- `GET /api/jobs/{id}` — xem trạng thái và kết quả tác vụ.
- `DELETE /api/jobs/{id}` — yêu cầu hủy tác vụ.
- **http://127.0.0.1:8000/docs** — tài liệu API tương tác.

Cài dependencies kiểm thử và chạy tests từ thư mục gốc:

```powershell
python -m pip install -r backend\requirements-dev.txt
python -m pytest backend\test -q
```

Smoke test có dùng trọng số mô hình thật và nội dung ảnh/video tổng hợp; nó kiểm tra pipeline có thể chạy, không đo độ chính xác OCR:

```powershell
python -m backend.test.smoke_models
```

## Cấu hình

Có thể đặt các biến môi trường trước khi chạy máy chủ:

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MODEL_DEVICE` | `cpu` | Thiết bị suy luận; chỉ chọn GPU khi môi trường PyTorch đã hỗ trợ CUDA |
| `MAX_UPLOAD_MB` | `200` | Dung lượng tệp tải lên tối đa, tính bằng MB |
| `MAX_VIDEO_SECONDS` | `600` | Thời lượng video tối đa, tính bằng giây |
| `VIDEO_INFERENCE_FPS` | `5` | Số khung hình video được phân tích mỗi giây |
| `PLATE_CONFIDENCE` | `0.3` | Ngưỡng phát hiện biển số |
| `CHARACTER_CONFIDENCE` | `0.25` | Ngưỡng phát hiện ký tự |

Ví dụ trong PowerShell:

```powershell
$env:VIDEO_INFERENCE_FPS = "2"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Tệp đầu vào và kết quả được lưu tạm trong `.runtime/`; ứng dụng tự tạo thư mục này khi khởi động. Không đưa dữ liệu runtime hoặc môi trường `.venv/` vào bộ mã nguồn nộp.

## Tài liệu liên quan

- [Tài liệu kỹ thuật và pipeline](docs/technical.md)
- [Ảnh mẫu và nhãn mong đợi](samples/README.md)
- [Thông tin metadata bộ dữ liệu huấn luyện](docs/training-dataset-metadata.json)
