# License Plate Detection & Recognition

Ứng dụng web nhận diện biển số xe trong ảnh và video, sử dụng **YOLO11** để phát hiện biển số và vùng ký tự, kết hợp **ResNet50** để phân loại ký tự. Frontend HTML/CSS/JavaScript và API FastAPI chạy chung một máy chủ; ứng dụng mặc định xử lý bằng CPU.

**[Mở bản demo](https://finances-joan-adventures-thousands.trycloudflare.com)**

Bản demo chạy trên **Nodaroo VPS**, truy cập qua **Cloudflare Tunnel**. Máy cá nhân không cần bật. Link Quick Tunnel có thể thay đổi khi tunnel được khởi động lại.

![Giao diện nhận diện biển số](giao-dien-da-trien-khai.png)

## Chức năng

- Nhận diện nhiều biển số trong một ảnh, hỗ trợ biển một hàng và hai hàng.
- Hiển thị khung biển số, ảnh cắt, ký tự, chuỗi kết quả và điểm confidence.
- Phân tích video, gộp các chuỗi giống nhau và lưu khoảng thời gian xuất hiện.
- Chọn kết quả để xem chi tiết hoặc tua video đến thời điểm tương ứng.
- Theo dõi tiến độ, hủy tác vụ, sao chép biển số, xuất CSV và tải ảnh/video kết quả.

Hỗ trợ ảnh **JPG, JPEG, PNG, WEBP, BMP** và video **MP4, MOV, AVI, MKV, WEBM**. Giới hạn mặc định: **200 MB/tệp**, video tối đa **10 phút**.

## Luồng nhận diện

1. YOLO11 phát hiện vùng biển số.
2. Cắt vùng biển số, lọc bilateral và tăng tương phản bằng CLAHE.
3. YOLO11 phát hiện các vùng ký tự.
4. Chuyển ảnh ký tự sang grayscale, padding, resize về 128 × 128 và chuẩn hóa.
5. ResNet50 phân loại từng ký tự trong bảng 32 nhãn.
6. Sắp xếp theo tọa độ, tách hàng và ghép chuỗi biển số.

Ứng dụng không tự chèn dấu chấm hoặc gạch nối vào chuỗi nhận diện. Xem [tài liệu kỹ thuật](docs/technical.md) để biết chi tiết pipeline và cấu hình model.

## Chạy trên máy cá nhân

### Yêu cầu

- Python **3.12 hoặc 3.13 bản 64-bit**.
- Git và [Git LFS](https://git-lfs.com/) để tải trọng số.
- RAM khởi điểm **2 GB**, vài GB dung lượng trống cho thư viện, model và kết quả.
- Internet khi tải mã nguồn và cài thư viện lần đầu.

### Tải mã nguồn và model

```bash
git lfs install
git clone https://github.com/nguyengiathanh1203/car-plate-detection-and-recognition.git
cd car-plate-detection-and-recognition
git lfs pull
```

Ba model được quản lý bằng Git LFS:

| Tệp | Vai trò |
| --- | --- |
| `backend/models/plate_detector.pt` | Phát hiện biển số |
| `backend/models/character_detector.pt` | Phát hiện vùng ký tự |
| `backend/models/resnet_training/best_model.pth` | Phân loại ký tự bằng ResNet50 |

Các tệp phải là trọng số thật, không phải tệp con trỏ Git LFS. Kiểm tra danh sách bằng `git lfs ls-files`.

### Windows

Mở PowerShell tại thư mục dự án:

```powershell
.\setup.cmd
.\run.cmd
```

`setup.cmd` tạo môi trường `.venv` và cài thư viện. Những lần sau chỉ cần chạy `run.cmd`, rồi mở **http://127.0.0.1:8000**. Cũng có thể nhấp đúp hai tệp trong File Explorer.

Giữ cửa sổ máy chủ mở khi sử dụng; nhấn **Ctrl+C** để dừng. Khi chuyển dự án sang máy hoặc thư mục khác, tạo lại môi trường bằng `setup.cmd`.

### Ubuntu 24.04

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv libgl1 libglib2.0-0
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000**. Nếu đăng nhập bằng `root` trên VPS, chạy các lệnh cài gói hệ thống mà không cần `sudo`.

### Docker

Sau khi tải đủ model:

```bash
docker build -t plate-recognition .
docker run --rm -p 7860:7860 plate-recognition
```

Mở **http://localhost:7860**. Dockerfile dùng PyTorch CPU; cổng mặc định là `7860` và có thể thay bằng biến môi trường `PORT`.

## Cách sử dụng

1. Chọn chế độ **Ảnh** hoặc **Video**, rồi tải tệp lên.
2. Bấm **Bắt đầu nhận diện** và theo dõi tiến độ. Lần đầu cần nạp model.
3. Chọn một kết quả để xem ảnh cắt, ký tự hoặc khoảng thời gian xuất hiện.
4. Sao chép chuỗi, xuất CSV hoặc tải ảnh/video đã xử lý.

Có sẵn ảnh kiểm tra trong [samples/images](samples/images):

| Ảnh mẫu | Chuỗi mong đợi |
| --- | --- |
| Xe máy — `motorbike_59U1_99271.jpg` | `59U1 99271` |
| Ô tô — `car_36A_38587.png` | `36A38587` |

## Triển khai trên Nodaroo VPS

Bản demo hiện chạy trên **Ubuntu 24.04, 6 GiB RAM**, với ứng dụng tại `/opt/plate-recognition`:

- FastAPI chạy tại `127.0.0.1:8000`, dùng một worker.
- Cloudflare Tunnel cung cấp đường truy cập HTTPS công khai.
- Backend và tunnel chạy trên VPS, độc lập với máy cá nhân.
- Sau khi VPS restart, cần khởi động lại backend và tunnel; Quick Tunnel có thể cấp link mới.

Xem [hướng dẫn cài đặt, khởi động và xem log](docs/deploy-nodaroo.md).

## Cấu hình

Đặt biến môi trường trước khi khởi động máy chủ:

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MODEL_DEVICE` | `cpu` | Thiết bị chạy model; CPU đã được kiểm tra |
| `MAX_UPLOAD_MB` | `200` | Dung lượng tối đa mỗi tệp, tính bằng MB |
| `MAX_VIDEO_SECONDS` | `600` | Thời lượng video tối đa, tính bằng giây |
| `VIDEO_INFERENCE_FPS` | `5` | Số khung hình phân tích mỗi giây, xấp xỉ theo FPS nguồn |
| `PLATE_CONFIDENCE` | `0.3` | Ngưỡng phát hiện biển số |
| `CHARACTER_CONFIDENCE` | `0.25` | Ngưỡng phát hiện vùng ký tự |

Ví dụ giảm số khung hình phân tích video trên Windows:

```powershell
$env:VIDEO_INFERENCE_FPS = "2"
.\run.cmd
```

## API

| Phương thức | Đường dẫn | Chức năng |
| --- | --- | --- |
| `GET` | `/api/health` | Kiểm tra model và giới hạn xử lý |
| `POST` | `/api/jobs` | Tạo tác vụ bằng multipart `file` và `kind` |
| `GET` | `/api/jobs/{id}` | Lấy trạng thái, tiến độ và kết quả |
| `DELETE` | `/api/jobs/{id}` | Yêu cầu hủy tác vụ |

`kind` nhận giá trị `image` hoặc `video`. Tài liệu API tương tác ở **http://127.0.0.1:8000/docs** khi chạy trên máy cá nhân.

## Kiểm tra và giới hạn

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest backend/test -q
```

Kết quả kiểm tra ngày **05/12/2026**: **17/17 bài kiểm tra đạt**. Đã kiểm tra thêm upload ảnh, xử lý video ngắn và tải kết quả trên VPS; hai ảnh mẫu đọc đúng các chuỗi ở bảng trên.

- Các ảnh mẫu là kiểm tra hồi quy, chưa đại diện cho accuracy trên toàn bộ dataset.
- Kiến trúc và forward của classifier đã được đối chiếu với notebook huấn luyện. Toàn bộ bước tạo dữ liệu ký tự trước huấn luyện vẫn chưa được xác minh đầy đủ.
- Confidence là điểm tham khảo của model, chưa phải xác suất được hiệu chuẩn.
- Video được lấy mẫu khoảng 5 khung hình/giây theo mặc định; biển xuất hiện quá nhanh có thể bị bỏ sót. Video đầu ra không có âm thanh.
- Gộp video dựa trên chuỗi nhận diện trùng khớp; danh sách kết quả không phải số lượng xe được theo dõi.
- Tác vụ và hàng đợi lưu trong bộ nhớ, mất khi máy chủ restart. Tệp xử lý nằm trong `.runtime` và được dọn theo cơ chế lưu tạm của ứng dụng.

## Cấu trúc dự án

```text
backend/                  API FastAPI, pipeline và cấu hình model
  models/                 Ba bộ trọng số được quản lý bằng Git LFS
  test/                   Kiểm tra logic, API và hồi quy model
frontend/                 Giao diện HTML, CSS, JavaScript
samples/                  Ảnh mẫu và chuỗi kết quả mong đợi
docs/                     Tài liệu kỹ thuật và hướng dẫn vận hành
src/                      Tệp nghiên cứu ban đầu
Dockerfile                Đóng gói ứng dụng với PyTorch CPU
setup.cmd                 Tạo môi trường và cài thư viện trên Windows
run.cmd / run.ps1         Khởi động ứng dụng trên Windows
```

Pipeline web sử dụng các module trong `backend/`. Môi trường `.venv`, cache và dữ liệu `.runtime` không được đưa vào Git.

## Tài liệu

- [Kiến trúc, API và cấu hình](docs/technical.md)
- [Triển khai Nodaroo VPS và Cloudflare Tunnel](docs/deploy-nodaroo.md)
- [Cách tính confidence và khung biển số](docs/confidence-and-outline.md)
- [Đối chiếu và sửa pipeline OCR](docs/ocr-fix.md)
- [Ảnh mẫu và nhãn mong đợi](samples/README.md)
