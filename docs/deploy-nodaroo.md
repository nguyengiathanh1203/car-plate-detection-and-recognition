# Chạy trên Nodaroo Docker VPS

Môi trường đã kiểm tra: Ubuntu 24.04, Linux x86_64, Python 3.12. Chạy FastAPI và model CPU trực tiếp trong VPS. Cấp ít nhất 2 GiB RAM; server của phiên triển khai này có 6 GiB.

## Vị trí ứng dụng

- Mã nguồn và ba model: `/opt/plate-recognition`.
- Python: `/opt/plate-recognition/.venv/bin/python`.
- Upload và kết quả tạm: `/opt/plate-recognition/.runtime`.
- Backend chỉ nghe tại `127.0.0.1:8000`; Cloudflare Tunnel có thể chuyển tiếp web ra ngoài.

## Cài mới

Đưa `backend/`, `frontend/` và ba model thật lên `/opt/plate-recognition`. Các lệnh sau chạy trong terminal Linux của server:

```bash
apt-get update
apt-get install -y python3 python3-venv libgl1 libglib2.0-0 curl ca-certificates
cd /opt/plate-recognition
python3 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r backend/requirements.txt
```

## Khởi động backend

Kiểm tra trước xem backend đã chạy chưa:

```bash
curl --fail http://127.0.0.1:8000/api/health
```

Nếu chưa chạy, khởi động:

```bash
cd /opt/plate-recognition
mkdir -p .runtime
nohup env PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  MODEL_DEVICE=cpu YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/Ultralytics \
  .venv/bin/python -m uvicorn backend.src.main:app \
  --host 127.0.0.1 --port 8000 --workers 1 \
  > .runtime/backend.log 2>&1 < /dev/null &
echo $! > .runtime/backend.pid
```

Giữ một worker vì trạng thái tác vụ nằm trong bộ nhớ tiến trình. Xem log bằng `tail -n 50 /opt/plate-recognition/.runtime/backend.log`.

### Log dự đoán

Sau mỗi tác vụ ảnh hoặc video hoàn tất, backend ghi một dòng `Prediction job <id>: {...}` vào log máy chủ. Theo dõi trực tiếp:

```bash
tail -f /opt/plate-recognition/.runtime/backend.log
```

JSON có `status` (`success` hoặc `no_plate_detected`), `processing_time_ms.total`, `backbone` và `plates`. Mỗi biển số có `plate_text`, `plate_confidence`, `plate_type`, `plate_bbox` và `characters` (chỉ số ký tự, nhãn, confidence, hàng tính từ 0). Chuỗi và confidence giữ nguyên kết quả model, không tự thêm dấu phân cách. Vùng phát hiện chưa đọc được ký tự có `plate_type: "unknown"`; không tìm thấy vùng biển số trả `plates: []` và `message: "No license plate detected."`.

Thời gian tính bằng mili giây từ lúc bắt đầu xử lý tệp đến khi tạo xong ảnh/video kết quả, không gồm upload, thời gian chờ và nạp model. Với video, một log tổng hợp được ghi khi xử lý xong tệp; các biển số giữ kết quả tốt nhất cùng `intervals` và `observations`, tọa độ theo khung hình đã resize dùng để nhận diện.

Giao diện có mục **Log dự đoán**, giữ tối đa 30 lần gần nhất trong phiên mở trang và nút **Tải log JSON** cho từng lần. API trả thêm `result.prediction_log` và `result.prediction_log_url`; tệp JSON nằm tại `.runtime/<id>/prediction.json`, được dọn cùng tác vụ theo thời hạn lưu tạm hiện có. Tác vụ lỗi hoặc bị hủy không tạo log kết quả thành công; lỗi xử lý vẫn được ghi bằng logger hiện có.

## Chia sẻ web bằng Cloudflare

Với `cloudflared` đã cài, lệnh sau mở URL công khai tạm thời:

```bash
cd /opt/plate-recognition
nohup cloudflared tunnel --url http://127.0.0.1:8000 \
  > .runtime/cloudflared.log 2>&1 < /dev/null &
echo $! > .runtime/cloudflared.pid
```

Lấy URL bằng:

```bash
grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' \
  /opt/plate-recognition/.runtime/cloudflared.log
```

Máy cá nhân có thể tắt sau khi ứng dụng và tunnel chạy trên VPS. Lệnh `nohup` giữ tiến trình khi thoát SSH, nhưng không tự khởi động lại sau khi VPS restart. Sau khi restart, đăng nhập và khởi động lại backend, rồi tunnel. Quick Tunnel tạo URL mới mỗi lần khởi động; muốn URL cố định, dùng named tunnel và tên miền riêng.

Không gửi mật khẩu SSH vào repository, cấu hình ứng dụng hoặc log.

## Kiểm tra ngày 05/12/2026

Đã cài Python 3.12, PyTorch CPU và các thư viện từ `backend/requirements.txt` trên VPS Ubuntu 24.04. Mã nguồn và đủ ba model nằm trong `/opt/plate-recognition`. Backend chạy nội bộ ở cổng 8000.

Health check, trang chủ và hai tệp frontend trả HTTP 200. Upload qua API đọc đúng `59U1 99271` và `36A38587` trên hai ảnh mẫu. Video MP4 ngắn từ ảnh mẫu đọc đúng `36A38587`; ảnh và video kết quả tải được. Backend dùng khoảng 725 MiB RSS sau các phép thử này. Đây là smoke test, chưa phải kiểm thử tải hoặc đánh giá độ chính xác trên dataset.

`cloudflared` 2026.12.0 đã được cài và tunnel công khai đã được mở sau khi người dùng xác nhận. URL hiện tại: https://finances-joan-adventures-thousands.trycloudflare.com . Trang chủ, frontend và health check trả HTTP 200 qua URL này; upload ảnh qua URL công khai đọc đúng `36A38587` và tải được ảnh kết quả. URL có thể đổi khi khởi động lại tunnel.

Tài liệu: [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/).
