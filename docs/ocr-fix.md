# Sửa sai lệch giữa inference và notebook huấn luyện

Nguồn đối chiếu: [Resnet basic 9e7f0a của nguyentunkit](https://www.kaggle.com/code/nguyentunkit/resnet-basic-9e7f0a), notebook công khai phiên bản 1, lấy qua API Kaggle.

## Nguyên nhân đã xác định

Notebook dùng `timm.create_model('resnet50', in_chans=1, num_classes=0, global_pool='', drop_path_rate=0.3)`, đầu vào grayscale 128×128, neck Conv 1×1 → BatchNorm → ReLU → global average pooling, dropout 0.3 và classifier LayerNorm → Linear → ReLU → Dropout → Linear.

Bản đầu suy ra cấu hình từ kích thước tensor nhưng dùng ảnh 64×64, backbone torchvision và GELU ở classifier. `load_state_dict(strict=True)` chỉ xác nhận tên và kích thước tensor khớp; nó không phát hiện việc dùng sai phép toán không có tham số hoặc sai kích thước ảnh đầu vào.

## Thay đổi

- Dùng đúng backbone `timm`, neck, dropout và `forward` như notebook. `pretrained=False` khi khởi tạo inference vì ngay sau đó toàn bộ trọng số được nạp từ `best_model.pth`; không tải trọng số ImageNet.
- Sửa kích thước đầu vào thành 128×128 và activation classifier thành ReLU.
- Giữ bảng 32 nhãn và mean/std lấy từ checkpoint; bảng nhãn khớp metadata công khai của dataset `giathnhnguyn1203/hrnet-data-for-train`.
- Giữ nguyên detector, tọa độ, thuật toán sắp xếp, trọng số và ảnh mẫu. Không thêm quy tắc sửa kết quả riêng cho biển số mẫu.
- Nếu `CHARACTER_SIZE` được đặt khác cấu hình đã xác nhận, báo lỗi thay vì âm thầm tạo dự đoán sai.

## So sánh trên cùng hai đầu vào

| Ảnh | Bản trước sửa | Sau sửa | Mong đợi |
| --- | --- | --- | --- |
| Xe máy hai hàng | `9141 222K1` | `59U1 99271` | `59U1 99271` |
| Ô tô một hàng | `0BK38987` | `36A38587` | `36A38587` |

Kết quả khớp toàn bộ chữ/số trên **2/2 ảnh hồi quy**. Baseline lấy từ cùng tệp ảnh đầu vào đã lưu, không lấy từ ảnh chụp màn hình. Những khác biệt JPEG giữa đầu vào đã lưu và ảnh gốc có thể ảnh hưởng dự đoán của bản cũ.

Đây là kiểm tra hồi quy cho hai lỗi cụ thể, không phải báo cáo accuracy trên test set. Dấu chấm/gạch nối không được detector ký tự cung cấp nên không tự chèn vào chuỗi.

## Phần chưa xác minh đầy đủ

Ảnh kết quả chạy thật trên trình duyệt: [xe máy hai hàng](ocr-motorbike.png) · [ô tô một hàng](ocr-car.png).

Notebook huấn luyện đọc trực tiếp mảng `.npy` grayscale 128×128 đã chuẩn bị sẵn. Nó không chứa mã tạo ảnh từ crop ký tự; metadata dataset cũng không mô tả đầy đủ padding/resize/khử nhiễu trước khi lưu mảng. Vì vậy `architecture_verified` là `true`, còn `training_config_verified` vẫn là `false`; chưa khẳng định toàn bộ tiền xử lý đã giống dữ liệu huấn luyện.

## Tệp được nạp khi chạy

Runtime chỉ nạp `plate_detector.pt`, `character_detector.pt` và `resnet_training/best_model.pth`. `checkpoint.pth` chỉ được đọc trước đó để trích metadata; không cần trong gói chạy. Thông số mean/std và bảng nhãn đã có trong `backend/model_config.json`.

Sau khi cập nhật cần chạy lại `setup.cmd` để cài `timm`, rồi dừng và khởi động lại FastAPI để thay model đang giữ trong bộ nhớ.
