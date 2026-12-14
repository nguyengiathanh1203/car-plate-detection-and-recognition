# Ảnh kiểm tra OCR

Các ảnh được người dùng cung cấp để tái hiện lỗi và kiểm tra hồi quy:

| Tệp | Biển số trong ảnh | Chuỗi chữ/số mong đợi |
| --- | --- | --- |
| `images/motorbike_59U1_99271.jpg` | `59-U1` / `992.71` (hai hàng) | `59U1 99271` |
| `images/car_36A_38587.png` | `36A-385.87` (một hàng) | `36A38587` |

Ảnh xe máy lấy lại từ đầu vào mà ứng dụng đã lưu trong lần chạy được chụp màn hình; ảnh ô tô là tệp đính kèm gốc. Không sửa chữ hoặc ký tự trên ảnh để làm mẫu.

Chạy ứng dụng, chọn ảnh trong `images/`, rồi bấm **Bắt đầu nhận diện**. Mô hình nhận diện chữ/số, không tự thêm dấu gạch nối hoặc dấu chấm.

Hai ảnh này chỉ dùng kiểm tra lỗi cụ thể, không đại diện cho độ chính xác trên toàn bộ dữ liệu. Chưa có video mẫu thực tế trong gói.
