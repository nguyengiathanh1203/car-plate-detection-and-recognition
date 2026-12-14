# Độ tin cậy và khung bám biển số

## Confidence

Danh sách kết quả có cột **Độ tin cậy**. Khi chọn một biển số, phần chi tiết hiển thị điểm chung và điểm của từng ký tự. CSV thêm cột `Độ tin cậy (%)`; ảnh/video tải về cũng ghi điểm chung trên nhãn khung.

Giữ nguyên cách tổng hợp điểm đã có trong backend:

```text
confidence = detection_confidence × recognition_confidence
detection_confidence = confidence từ YOLO phát hiện biển số
recognition_confidence = trung bình softmax confidence của các ký tự từ classifier
```

Các giá trị API nằm trong khoảng 0–1, giao diện hiển thị phần trăm với một chữ số thập phân. Điểm thiếu hiển thị `—`, không suy thành 0%. Không có ký tự đọc được thì điểm tổng hợp bằng 0. Điểm ký tự là confidence classifier; confidence của YOLO phát hiện từng vùng ký tự vẫn có trong `characters[].detection_confidence`.

**Đây là điểm tổng hợp tham khảo, chưa hiệu chuẩn thành xác suất toàn bộ biển số được đọc đúng.** Điểm softmax làm tròn thành 100,0% không chứng minh dự đoán chắc chắn đúng; accuracy cần đo trên tập có nhãn chuẩn.

Video gộp cùng chuỗi và giữ ảnh cắt, điểm tin cậy, ký tự và hình học từ cùng lần nhận diện có điểm chung tốt nhất. Không ghép điểm cao của khung hình này với ảnh cắt từ khung hình khác.

## Khung vẽ

Trước đây `bbox` dùng cả phần padding 3% của vùng cắt OCR. Bản sửa tách:

- `crop_bbox`: vùng cắt có padding, tiếp tục dùng để nhận diện, giữ nguyên kết quả OCR đã sửa.
- `detection_bbox`: khung gốc từ detector, không thêm padding.
- `bbox`: hình chữ nhật bao khung hiển thị.
- `polygon`: bốn góc của khung hiển thị nếu có thể ước lượng; frontend và ảnh/video xuất ra vẽ cùng các góc này.
- `geometry_source`: `contour`, `characters` hoặc `detector`, dành cho kiểm tra kỹ thuật.

Ưu tiên tìm đường viền tứ giác trong vùng biển số, có kiểm tra diện tích, vị trí, góc và khả năng bao chứa các tâm ký tự. Nếu đường viền chưa rõ nhưng có ít nhất bốn ký tự phủ đủ vùng, dùng hướng hàng ký tự và kích thước glyph để ước lượng khung xoay có khoảng đệm nhỏ. Nếu không đủ bằng chứng, giữ khung detector không padding.

Khung ước lượng từ ký tự bám theo hướng và phạm vi chữ/số; nó không phải kết quả segmentation chính xác từng pixel của viền vật lý. Việc này chỉ thay đổi cách vẽ, không nắn hoặc cắt lại ảnh đầu vào classifier. Video áp dụng hình học trên từng khung hình được xử lý; không thêm bộ theo dõi xe hoặc nội suy chuyển động giữa các mẫu.

## Kiểm tra

- Hai ảnh mẫu vẫn đọc `59U1 99271` và `36A38587` bằng model thật.
- Kiểm tra khung nghiêng tổng hợp, fallback khi thiếu viền và loại hình chữ nhật nhỏ của ký tự.
- Kiểm tra điểm số và hình học được giữ đồng bộ khi chọn lần xuất hiện tốt nhất trong video.
- Kiểm tra trình duyệt: cột confidence, confidence từng ký tự, dữ liệu thiếu/0%, SVG khung nghiêng, CSV và bố cục điện thoại.
