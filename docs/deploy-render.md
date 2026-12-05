# Triển khai lên Render

Frontend và API FastAPI chạy chung trong một Docker Web Service. Cấu hình nằm trong `render.yaml`: Singapore, CPU, 1 instance, 1 Uvicorn worker, health check `/api/health`. Docker dùng `PORT` do Render cung cấp; chạy Docker ở máy cá nhân mặc định dùng cổng 7860.

## Chuẩn bị mã nguồn

Đưa các tệp sau lên cùng nhánh GitHub dùng để deploy:

- `render.yaml`, `Dockerfile`, `.dockerignore`, `.gitattributes`.
- Toàn bộ `backend/` và `frontend/`.
- Ba model thật trong `backend/models/`: `plate_detector.pt`, `character_detector.pt`, `resnet_training/best_model.pth`.

`.gitattributes` đã cấu hình Git LFS cho `.pt` và `.pth`. Trước khi commit model, chạy `git lfs install`. Sau khi push, kiểm tra `git lfs ls-files` có đủ ba model. Không đưa `.venv`, `.env` hoặc `.runtime` lên GitHub. Docker build sẽ dừng nếu model bị thiếu hoặc chỉ có tệp con trỏ Git LFS; nếu gặp lỗi này, kiểm tra model đã được upload lên LFS và bản checkout của Render đã tải chúng đầy đủ.

## Tạo dịch vụ

1. Đăng nhập [Render Dashboard](https://dashboard.render.com/), chọn **New → Blueprint** và kết nối repository GitHub.
2. Chọn nhánh có mã nguồn mới và đường dẫn Blueprint `render.yaml` ở thư mục gốc.
3. Xem lại cấu hình và chi phí trước khi xác nhận tạo dịch vụ. Blueprint đang chọn **1 CPU / 2 GB RAM (`1c-2g`)**, là gói trả phí. Đây là cấu hình khởi điểm; nếu xử lý ảnh/video bị hết RAM, tăng lên **2 CPU / 4 GB (`2c-4g`)**. Chưa có kiểm thử tải trên Render.
4. Bắt đầu deploy và chờ trạng thái **Live**. Lần đầu cần tải thư viện PyTorch và build Docker image.
5. Mở URL Render cấp. Kiểm tra `/api/health` trả `status: "ok"` và `models_present: true`, rồi thử tải ảnh để xác minh nhận diện thực tế.

Nếu tạo thủ công bằng **New → Web Service**, chọn Docker, Dockerfile `./Dockerfile`, build context là thư mục gốc, region Singapore, và health check `/api/health`. Để trống Docker Command để dùng lệnh trong Dockerfile.

## Vận hành

- Giữ **1 instance / 1 worker**: hàng đợi và trạng thái tác vụ được lưu trong bộ nhớ tiến trình.
- Auto deploy đang tắt để chủ động chọn thời điểm cập nhật. Sau khi push mã mới, chọn **Manual Deploy → Deploy latest commit**.
- Upload và kết quả trong `.runtime` là dữ liệu tạm. Chúng mất khi service restart hoặc redeploy; lịch sử tác vụ cũng mất vì đang lưu trong bộ nhớ. Tải kết quả cần giữ về máy trước khi cập nhật.
- Không gắn disk vào `/app/backend/models`: model đã nằm trong image; disk trống sẽ che khuất chúng.
- Gói Free chỉ có 512 MB RAM; chưa được xác minh đủ cho cả YOLO và ResNet. Dịch vụ khởi động được chưa chứng minh nhận diện ảnh/video chạy được.

## Kiểm tra Docker tại máy

```powershell
docker build -t car-plate-recognition:render .
docker run --rm -p 10000:10000 -e PORT=10000 car-plate-recognition:render
```

Mở `http://localhost:10000` và `http://localhost:10000/api/health`.

Đã kiểm tra ngày 05/12/2026: Docker image build thành công, container Linux chạy với giới hạn 1 CPU / 2 GB RAM, frontend và health check trả HTTP 200. Upload qua API đọc đúng `59U1 99271` và `36A38587` trên hai ảnh mẫu; video MP4 ngắn tạo từ ảnh mẫu được xử lý và tải kết quả thành công. Bộ kiểm tra hiện có đạt 17/17 trên môi trường Windows. Blueprint hợp lệ theo schema chính thức của Render. Các kiểm tra này chưa phải deployment hoặc kiểm thử tải trên Render.

Tài liệu chính thức: [Docker](https://render.com/docs/docker), [Blueprint](https://render.com/docs/blueprint-spec), [compute plans](https://render.com/docs/compute-plans), [ephemeral filesystem](https://render.com/docs/deploys#ephemeral-filesystem).
