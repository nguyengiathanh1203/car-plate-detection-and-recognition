---
title: Car Plate Detection And Recognition
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# License Plate Detection and Recognition

[![Python](https://img.shields.io/badge/Python-3.13.15-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO-purple.svg)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-blue.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple.svg)](https://pandas.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange.svg)](https://matplotlib.org/)

## Table of Contents
- [Introduction](#1-introduction)
- [Dataset](#2-dataset)
- [Methodology](#3-methodology)
- [Experimental Setup](#4-experimental-setup)
- [Results and Discussion](#5-results-and-discussion)
- [Installation and Usage](#6-installation-and-usage)
- [Conclusion](#7-conclusion)
- [References](#8-references)

## 1. Introduction

This project develops an end-to-end license plate detection and recognition system using **YOLOv11** for license plate localization and bounding-box detection, combined with a **CNN-based Optical Character Recognition (OCR)** model for character recognition.

The project also implements an end-to-end benchmarking pipeline to evaluate detection accuracy, recognition performance, and inference time. Furthermore, the system is deployed through **web and mobile applications**, providing user-friendly interfaces for license plate detection and recognition in practical scenarios.

## 2. Dataset

## 3. Methodology

## 4. Experimental Setup

## 5. Results and Discussion

## 6. Installation and Usage

### Deploy lên Nodaroo Docker VPS

Xem [hướng dẫn Nodaroo](docs/deploy-nodaroo.md) để chạy FastAPI và model CPU trên Ubuntu, kiểm tra API và chia sẻ web qua Cloudflare Tunnel. Ứng dụng và tunnel chạy trên VPS nên máy cá nhân có thể tắt.

### Deploy lên Render

Dùng Docker Web Service và Blueprint [`render.yaml`](render.yaml). Xem [hướng dẫn triển khai Render](docs/deploy-render.md) để chuẩn bị Git LFS, tạo dịch vụ và kiểm tra nhận diện. Blueprint chọn gói CPU/RAM trả phí; xem lại chi phí trên Render trước khi tạo dịch vụ.

### Nhận diện biển số — Bản chạy thử trên Windows

Gói gồm frontend, backend FastAPI và đủ ba model cần để chạy nhận diện ảnh/video. Không cần PyCharm, Node.js hoặc GPU; ứng dụng mặc định chạy CPU.

#### Chạy trong 3 bước

1. **Giải nén toàn bộ ZIP** vào một thư mục có quyền ghi, ví dụ `D:\License_Recognition_Demo`. Không chạy trực tiếp tệp bên trong cửa sổ ZIP.
2. Cài **Python 3.12 hoặc 3.13 bản 64-bit** nếu máy chưa có, bật **Python Launcher** hoặc **Add python.exe to PATH**. Sau đó **nhấp đúp `setup.cmd`**, chờ thông báo `Setup completed`. Lần này cần Internet để tải thư viện.
3. **Nhấp đúp `run.cmd`**, giữ cửa sổ terminal mở và truy cập **http://127.0.0.1:8000** bằng Chrome hoặc Edge.

Những lần sau chỉ cần chạy `run.cmd`. Nhấn **Ctrl+C** trong terminal để dừng máy chủ.

Nếu chạy bằng PowerShell, mở terminal trong thư mục có README này:

```powershell
.\setup.cmd
.\run.cmd
```

Không cần kích hoạt môi trường ảo thủ công. `setup.cmd` tự tạo `.venv` trong thư mục giải nén. Khi chuyển gói sang máy khác hoặc chuyển vị trí thư mục, hãy giải nén ZIP vào vị trí mới và chạy lại `setup.cmd`.

#### Yêu cầu

- Windows 10/11 bản 64-bit.
- Python 3.12 hoặc 3.13 bản 64-bit. Tải từ [trang Python cho Windows](https://www.python.org/downloads/windows/); chọn bản 64-bit phù hợp, không dùng bản 32-bit.
- Internet cho lần cài thư viện đầu tiên. Tệp ZIP không bao gồm các thư viện Python; quá trình cài có thể tải vài trăm MB và mất vài phút tùy mạng/máy.
- Chừa thêm vài GB trống cho thư viện và tệp kết quả.

#### Thử nhận diện

1. Chọn **Ảnh** hoặc **Video**, rồi **Chọn tệp**.
2. Bấm **Bắt đầu nhận diện**, chờ xử lý. Lần đầu cần nạp model nên có thể lâu hơn.
3. Ảnh nhiều biển số: mỗi vùng là một dòng; bấm dòng để xem ảnh cắt và các ký tự đã sắp xếp.
4. Video nhiều biển số: xem danh sách kết quả, bấm dòng hoặc khoảng thời gian để tua đến lần xuất hiện tương ứng.
5. Có thể tải ảnh/video kết quả, sao chép chuỗi biển số hoặc xuất CSV.

Bản này có **confidence** cho cả biển số và từng ký tự, đồng thời khung hiển thị bám sát và xoay theo hướng biển số khi đủ thông tin. Confidence là điểm tham khảo của model, không phải xác suất đã được hiệu chuẩn. Xem [cách tính điểm và khung vẽ](docs/confidence-and-outline.md).

Có sẵn hai ảnh mẫu trong `samples/images/`: xe máy `59-U1 / 992.71` và ô tô `36A-385.87`. Kết quả chữ/số mong đợi lần lượt là `59U1 99271` và `36A38587`; không tự chèn dấu chấm hoặc gạch nối.

Mặc định tối đa **200 MB/tệp**, video tối đa **10 phút**. Hỗ trợ ảnh JPG/PNG/WEBP/BMP và video MP4/MOV/AVI/MKV/WEBM; khuyên dùng MP4. Không cần bật GPU.

#### Trạng thái bản thử nghiệm

**Đã sửa classifier theo notebook huấn luyện của người dùng:** backbone `timm`, forward, ReLU và đầu vào 128×128. Hai ảnh hồi quy kèm theo hiện đọc đúng toàn bộ chữ/số. Đây chưa phải đánh giá accuracy trên tập test đầy đủ; mã tạo dữ liệu `.npy` vẫn chưa mô tả toàn bộ bước padding/resize từ crop. Giao diện tiếp tục hiển thị giới hạn xác minh này. Xem [báo cáo sửa OCR](docs/ocr-fix.md).

Nếu đang dùng bản ZIP trước, hãy giải nén bản mới vào thư mục riêng, chạy `setup.cmd` để cài thêm `timm`, rồi dừng máy chủ cũ bằng Ctrl+C trước khi chạy bản mới. Model đã nạp trong bộ nhớ chỉ đổi khi khởi động lại máy chủ.

Video mặc định phân tích khoảng **5 khung hình/giây**, có thể bỏ sót biển xuất hiện quá nhanh. Video kết quả **không có âm thanh**. Các chuỗi giống nhau được gộp và lưu nhiều khoảng xuất hiện; danh sách không đại diện cho số xe được theo dõi.

#### Cấu trúc thư mục

```text
README.md                              Hướng dẫn này (kèm metadata Hugging Face Spaces)
Dockerfile                             Cấu hình đóng gói chạy trên Hugging Face Spaces
.gitattributes                         Cấu hình Git LFS cho trọng số mô hình (*.pt, *.pth)
setup.cmd                              Cài môi trường và thư viện (Windows)
run.cmd / run.ps1                      Khởi động ứng dụng (Windows)
giao-dien-da-trien-khai.png            Ảnh giao diện tham khảo
src/
├── preprocess.py                      Tiền xử lý dữ liệu
└── vit.py                             Kiến trúc Vision Transformer
frontend/                              Giao diện HTML/CSS/JavaScript
backend/
├── requirements.txt                   Phiên bản thư viện đã dùng
├── model_config.json                  Cấu hình và bảng nhãn classifier
├── models/
│   ├── plate_detector.pt
│   ├── character_detector.pt
│   └── resnet_training/best_model.pth
└── ...                                Mã pipeline và API
docs/
├── technical.md                       Tài liệu kỹ thuật
└── architecture.png                   Sơ đồ kiến trúc đã chốt
samples/                               Ảnh mẫu và nhãn chuẩn
```

Ảnh mẫu và nhãn chuẩn nằm trong `samples/`; có thể dùng ngay bằng nút **Chọn tệp**.

Gói không kèm `.venv`, cache, dữ liệu tải lên/kết quả thử, thông tin IDE hoặc `checkpoint.pth` dùng để tiếp tục huấn luyện. `checkpoint.pth` không cần cho chạy ứng dụng; metadata cần dùng đã có trong `model_config.json`.

#### Khi gặp lỗi

- **Không tìm thấy Python:** cài Python 3.12 hoặc 3.13 64-bit và bật launcher/PATH, rồi chạy lại `setup.cmd`.
- **`No module named ...` hoặc cài chưa xong:** chạy lại `setup.cmd`; giữ cửa sổ lỗi để xem nguyên nhân. Kiểm tra mạng và dung lượng đĩa.
- **Trang web không mở được:** kiểm tra `run.cmd` vẫn chạy và có dòng `Uvicorn running`. Không mở `frontend/index.html` để nhận diện thực tế.
- **Cổng 8000 đã được dùng:** dừng máy chủ cũ bằng Ctrl+C. Có thể dùng lệnh dưới từ thư mục chứa README này, rồi mở **http://127.0.0.1:8001**:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

- **Chuyển thư mục rồi không chạy được:** giải nén lại ZIP tại vị trí muốn dùng và chạy lại `setup.cmd`, vì môi trường ảo chứa đường dẫn của máy cài đặt.

Tài liệu: [kiến trúc, API, cấu hình và kiểm tra](docs/technical.md) | [ảnh giao diện](giao-dien-da-trien-khai.png).

### Deploy lên Hugging Face Spaces (Docker)

1. Tạo Space mới trên [Hugging Face Spaces](https://huggingface.co/new-space), chọn **SDK: Docker** (Blank), phần cứng **CPU basic (2 vCPU · 16 GB RAM · Free)** và tạo một **User Access Token** có quyền **Write**.
2. Commit mã nguồn (Git LFS đã được cấu hình sẵn trong `.gitattributes` cho `*.pt` và `*.pth`) rồi đẩy lên Space:

```powershell
git add .
git commit -m "Add web app and Hugging Face Spaces Docker config"
git remote add hf https://huggingface.co/spaces/<ten-tai-khoan>/<ten-space>
git push hf main
```

3. Khi được hỏi tài khoản/mật khẩu Git, nhập `<ten-tai-khoan>` và dán **Access Token (Write)** làm mật khẩu. Space sẽ tự build `Dockerfile` và chạy tại `https://<ten-tai-khoan>-<ten-space>.hf.space`.

## 7. Conclusion

## 8. References
