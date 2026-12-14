# NGUỒN DỮ LIỆU SỬ DỤNG TRONG ĐỀ TÀI NHẬN DIỆN BIỂN SỐ XE

## 1. Các nguồn dữ liệu

### 1.1. Global v13 — License Plate Recognition

Global v13 thuộc dự án License Plate Recognition trên Roboflow Universe, được sử dụng cho giai đoạn YOLO1 nhằm phát hiện vị trí biển số trong ảnh phương tiện. Dữ liệu được xử lý độc lập, lấy cách chia tập huấn luyện, xác thực và kiểm tra của bộ gốc làm cơ sở.

Nguồn: [License Plate Recognition — Roboflow Universe Projects](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e).

### 1.2. Roboflow OCR v1 — Licence Plate VN

Roboflow OCR v1 được tải theo định dạng nhãn YOLOv8 và sử dụng cho giai đoạn YOLO2 nhằm phát hiện vùng ký tự trên biển số. Các khung ký tự được gộp về một lớp phát hiện `char_num`. Đồng thời, ảnh ký tự cắt theo nhãn gốc của nguồn này được sử dụng để xây dựng dữ liệu học OCR.

Nguồn: [OCR — Licence Plate VN](https://universe.roboflow.com/licence-plate-vn/ocr-stypd).

### 1.3. Winter2897 — YOLO OCR

Bộ YOLO OCR do Winter2897 giới thiệu được sử dụng để bổ sung ảnh ký tự cho dữ liệu học OCR. Nguồn có nhãn khung ký tự, cho phép cắt ảnh và đối chiếu nhãn với bảng lớp của bộ phân loại.

Nguồn: [Dataset — Real-time Auto License Plate Recognition with Jetson Nano](https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md).

### 1.4. CCPD2019 — Chinese City Parking Dataset

CCPD2019 cung cấp ảnh biển số xe Trung Quốc, trong đó thông tin hình học và nội dung biển số được mã hóa trong tên tệp. Nguồn không có sẵn khung bao của từng ký tự, vì vậy cần thực hiện bước định vị và cắt ký tự. Các chữ số và chữ cái Latin thuộc bảng 32 lớp được lựa chọn để bổ sung cho dữ liệu học OCR; ký tự Hán và các ký tự ngoài phạm vi được loại bỏ.

Nguồn: [CCPD — Chinese City Parking Dataset](https://github.com/detectRecog/CCPD).

### 1.5. Capstone Team 3 — Plate Character Classification v1

Plate Character Classification v1 của Capstone Team 3 là bộ dữ liệu phân loại ảnh ký tự, được sử dụng riêng cho kiểm tra OCR. Ba phần train, valid và test gốc được hợp nhất thành nguồn kiểm tra, sau đó lọc theo bảng 32 lớp và xử lý các trường hợp gần trùng. Tập kiểm tra sau xử lý gồm 10.620 ảnh.

Nguồn: [Plate Character Classification — Capstone Team 3, phiên bản 1](https://universe.roboflow.com/capstone-team-3/plate-character-classification/dataset/1).

## 2. Phân công dữ liệu theo nhiệm vụ

| Thành phần | Nguồn dữ liệu | Mục đích sử dụng |
| --- | --- | --- |
| YOLO1 | Global v13 | Huấn luyện và đánh giá mô hình phát hiện biển số. |
| YOLO2 | Roboflow OCR v1 | Huấn luyện và đánh giá mô hình phát hiện vùng ký tự. |
| OCR — tập huấn luyện | Roboflow OCR v1, Winter2897 và CCPD2019 | Lựa chọn 5.000 ảnh cho mỗi lớp trong 32 lớp, tổng cộng 160.000 ảnh. |
| OCR — tập xác thực | Roboflow OCR v1, Winter2897 và CCPD2019 | Lựa chọn 1.000 ảnh cho mỗi lớp trong 32 lớp, tổng cộng 32.000 ảnh. |
| OCR — tập kiểm tra Capstone | Capstone Team 3 v1 | Kiểm tra phân loại ký tự trên nguồn riêng, gồm 10.620 ảnh sau xử lý. |
| OCR — tập kiểm tra phần dư | Phần dữ liệu chưa sử dụng của nguồn gộp Roboflow OCR v1, Winter2897 và CCPD2019 | Lựa chọn 500 ảnh cho mỗi lớp; riêng lớp Q có 17 ảnh hợp lệ, tổng cộng 15.517 ảnh. |

Hai tập kiểm tra OCR có vai trò bổ sung cho nhau và được đánh giá riêng. Tập Capstone sử dụng nguồn riêng, trong khi tập kiểm tra phần dư phản ánh dữ liệu từ các nguồn đã dùng để xây dựng tập huấn luyện và xác thực. Việc lựa chọn mẫu được thực hiện theo nhóm ảnh nguồn, kết hợp kiểm tra giao nhau giữa các tập nhằm hạn chế rò rỉ dữ liệu.

## 3. Nguồn dữ liệu sau khi tăng cường ảnh đầu vào cho mô hinh phân loại OCR.
Dữ liệu được tăng cường, thêm nhiễu ảnh như giảm pixel, nghiêng khoảng 4-6 đọ so với ảnh gốc,... sau đó được lưu lại dưới dạng file .npy trên kaggle [Training data for ocr](https://www.kaggle.com/datasets/giathnhnguyn1203/hrnet-data-for-train)