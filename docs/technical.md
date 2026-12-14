# Nhận diện biển số trong ảnh và video

Giao diện HTML/CSS/JavaScript và backend FastAPI chạy cùng địa chỉ, không cần Node.js để sử dụng. Ảnh hỗ trợ nhiều vùng biển số; video hiển thị video kết quả, danh sách các chuỗi biển số và từng khoảng thời gian xuất hiện.

## Chạy bản đóng gói

Xem [README ở ngoài cùng](../README.md): cài Python 3.12 hoặc 3.13 64-bit, chạy `setup.cmd` một lần, sau đó chạy `run.cmd` ở ngoài cùng và mở http://127.0.0.1:8000. Không cần cài Node.js hoặc PyCharm. Môi trường `.venv` được tạo trên máy nhận, không được kèm trong ZIP.

`checkpoint.pth` phục vụ huấn luyện không được kèm; metadata cần để chạy có trong `backend/model_config.json`. Công cụ `inspect_models.py` chỉ dành cho người có checkpoint gốc.


## Cấu trúc

```text
frontend/                     Giao diện và xử lý tương tác
backend/src/main.py           Điều phối tác vụ, tiến độ và hủy xử lý
backend/src/pipeline.py       Luồng nhận diện dùng chung cho ảnh và video
backend/src/preprocessing.py  Đọc ảnh, cắt vùng, xử lý ánh sáng và khử nhiễu
backend/src/classifier.py     Nạp bộ phân loại ResNet50 và chuẩn hóa ký tự
backend/src/plate_assembly.py Sắp xếp tọa độ, ghép chuỗi, gộp kết quả video
backend/src/model_config.json Metadata và cấu hình bộ phân loại ký tự
backend/models/               Ba tệp trọng số suy luận đã huấn luyện sẵn
backend/test/                 Kiểm thử logic, hồi quy trọng số thật và ranh giới mô-đun
training/                     Mã nguồn huấn luyện và công cụ kiểm tra checkpoint độc lập
.runtime/                     Tệp đầu vào/kết quả sinh tự động, không đưa vào Git
```

## Luồng theo sơ đồ đã chốt

Sơ đồ gốc: [architecture.png](architecture.png).

Ảnh hoặc khung hình → YOLO11s phát hiện biển số → crop biển số → bilateral filter giữ cạnh và CLAHE cải thiện tương phản cục bộ → YOLO11s phát hiện vùng ký tự → crop từng ký tự và giữ tọa độ → grayscale, padding vuông, resize, chuẩn hóa → ResNet50 classifier → tách hàng theo tọa độ → sắp xếp trái sang phải, hàng trên trước → ghép chuỗi. Bộ lọc không thể khôi phục ký tự đã mất hoàn toàn do chói sáng.

Không tự chèn dấu chấm/gạch nối mà mô hình không nhận diện. Hai hàng được giữ trong `lines`; `text` nối các hàng bằng khoảng trắng.

## Trạng thái mô hình: cần đọc trước khi đánh giá độ chính xác

Hai detector có metadata YOLO11s và nhãn `license_plate` / `char_num`. `checkpoint.pth` cung cấp 32 nhãn, mean/std grayscale và cấu trúc trọng số. `best_model.pth` có backbone ResNet50 grayscale, projection 2048 → 256 và classifier 256 → 256 → 32. Mã ứng dụng nạp trọng số với `strict=True`, không bỏ qua tham số thiếu/sai.

**Đã đối chiếu kiến trúc và forward với [notebook ResNet người dùng cung cấp](https://www.kaggle.com/code/nguyentunkit/resnet-basic-9e7f0a).** Bản sửa dùng đúng backbone `timm`, ảnh grayscale 128×128, neck Conv-BN-ReLU-GAP, dropout 0.3 và classifier LayerNorm-Linear-ReLU-Dropout-Linear. Hai ảnh hồi quy hiện đọc đúng chữ/số: `59U1 99271` và `36A38587`; xem [báo cáo sửa lỗi](ocr-fix.md) và [ảnh mẫu](../samples/README.md).

Notebook đọc ảnh đã được chuẩn bị trong `.npy`, chưa có đầy đủ mã tạo ảnh ký tự từ crop. Vì vậy `architecture_verified: true` nhưng `training_config_verified: false`; chưa xác nhận toàn bộ bước padding/resize trước khi tạo dataset hoặc đánh giá accuracy trên test set. Không bật cờ xác minh đầy đủ chỉ dựa vào hai ảnh mẫu. Runtime không nạp `checkpoint.pth`: chỉ dùng ba tệp detector và `best_model.pth`, cùng bảng nhãn/mean/std lưu trong `model_config.json`.

Có thể kiểm tra metadata của **các model cục bộ tin cậy** bằng `training/inspect_models.py`; không dùng công cụ này với tệp tải lên.

## Ảnh và video có nhiều biển

- Ảnh: mỗi vùng phát hiện là một dòng, kể cả khi chuỗi trùng nhau. Chọn dòng hoặc khung để xem ảnh cắt và thứ tự ký tự.
- Video: phân tích khoảng 5 khung hình/giây mặc định, xuất MP4 H.264 cùng trục thời gian ở tốc độ lấy mẫu này, **không có âm thanh**. Video gốc được đọc tuần tự, chỉ các khung hình được lấy mẫu chạy nhận diện. Có thể bỏ sót xe đi quá nhanh giữa hai mẫu.
- Gộp video theo chuỗi chữ/số khớp chính xác; lưu nhiều khoảng xuất hiện riêng biệt. Không dùng fuzzy matching để tránh gộp nhầm hai biển gần giống. Đây là danh sách kết quả nhận diện, **không phải bộ đếm số xe hoặc hệ thống theo dõi danh tính xe**. Chuỗi đọc sai có thể tạo dòng mới.
- Chọn dòng hoặc khoảng thời gian để tua video. CSV có UTF-8 BOM để mở bằng Excel.
- Tác vụ chạy tuần tự, tối đa 4 tác vụ chưa hoàn tất. Hủy có hiệu lực giữa các bước nhận diện, không ngắt phép tính đang chạy. Lần nạp model đầu có thể lâu hơn các lần sau.

## Cấu hình

Giới hạn mặc định: 200 MB/tệp, video 10 phút; ảnh tối đa 40 megapixel, thu nhỏ tối đa 2400 px; video thu nhỏ cạnh dài tối đa 1280 px.

Các biến môi trường được đọc khi khởi động:

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MODEL_DEVICE` | `cpu` | `cpu` hoặc `0` cho GPU nếu đã cài PyTorch CUDA phù hợp |
| `VIDEO_INFERENCE_FPS` | `5` | Số khung hình phân tích mỗi giây, được làm tròn theo FPS nguồn |
| `MAX_UPLOAD_MB` | `200` | Giới hạn dung lượng tệp |
| `MAX_VIDEO_SECONDS` | `600` | Giới hạn thời lượng video |
| `PLATE_CONFIDENCE` | `0.3` | Ngưỡng detector biển số |
| `CHARACTER_CONFIDENCE` | `0.25` | Ngưỡng detector ký tự |
| `CHARACTER_SIZE` | `128` | Phải khớp cấu hình huấn luyện; giá trị khác sẽ báo lỗi |

Ví dụ PowerShell: `$env:VIDEO_INFERENCE_FPS = '10'` trước khi chạy máy chủ. Tăng FPS sẽ tăng thời gian xử lý. Mặc định chạy loopback trên máy cá nhân, không công khai máy chủ. Tệp kết quả cũ hơn 24 giờ được dọn khi khởi động/nhận tác vụ; đầu vào được xóa sau xử lý. Trạng thái tác vụ mất khi khởi động lại máy chủ.

## API

- `GET /api/health`: trạng thái tệp mô hình, giới hạn và cấu hình classifier.
- `POST /api/jobs`: multipart `file`, `kind=image|video`; trả ID tác vụ, HTTP 202.
- `GET /api/jobs/{id}`: trạng thái `queued/processing/completed/failed/cancelled`, tiến độ, thông báo, kết quả hoặc lỗi.
- `DELETE /api/jobs/{id}`: yêu cầu hủy.
- `/docs`: tài liệu API tương tác của FastAPI.

Kết quả có `plates`, mỗi phần tử có `id`, `text`, `lines`, `characters`, `bbox`, `crop_url`, `confidence`; video thêm `intervals` và `observations`. Tọa độ biển số tính trên ảnh đầu ra đã resize, tọa độ ký tự tính trong ảnh crop.

API cũng trả `detection_confidence`, `recognition_confidence`, `detection_bbox`, `crop_bbox`, `polygon` và `geometry_source`. Confidence được hiển thị trong danh sách, chi tiết từng ký tự, CSV và nhãn ảnh/video. Khung hiển thị được tách khỏi vùng cắt có padding để giữ nguyên OCR; xem [confidence và khung bám biển số](confidence-and-outline.md).

## Kiểm tra

Cài `backend/requirements-dev.txt`, chạy từ thư mục gốc của repo:

```powershell
.\.venv\Scripts\python.exe -m pytest backend/test -q
```

Kiểm tra nạp trọng số/thực thi pipeline bằng `backend/test/smoke_models.py`. Test dùng ảnh/video tổng hợp chỉ xác minh khả năng chạy, **không đánh giá chất lượng OCR**. Cần ảnh/video thực tế có nhãn chuẩn để đánh giá độ chính xác.
