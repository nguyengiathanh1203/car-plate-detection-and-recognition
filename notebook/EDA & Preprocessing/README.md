# Hướng dẫn sử dụng thư mục 05_Notebook

Thư mục lưu các notebook phân tích và chuẩn bị dữ liệu cho ba nhiệm vụ: phát hiện biển số (YOLO1), phát hiện vùng ký tự (YOLO2) và phân loại ký tự (OCR). Các tệp trong thư mục phục vụ chuẩn bị dữ liệu, xem báo cáo và kiểm tra bộ nạp; không phải notebook huấn luyện mô hình.

## 1. Chọn notebook theo công việc

| Công việc | Tệp cần mở |
| --- | --- |
| Xem phân tích và ảnh rà soát YOLO1 | `Phan_tich_va_chuan_bi_du_lieu_bien_so.ipynb` |
| Phân tích, xử lý và xuất dữ liệu YOLO2 | `Phan_tich_va_chuan_bi_YOLO2.ipynb` |
| Xem kết quả OCR hiện tại và nạp thử dữ liệu | `OCR_Xem_va_Nap_Ban_04_Test_Capstone.ipynb` |
| Xử lý và xuất bộ OCR với test Capstone | `OCR_Xu_ly_Ban_04_Test_Capstone.ipynb` |
| Tạo hoặc xem tập test OCR riêng từ phần dư | `OCR_Test_rieng_tu_phan_du_500_moi_ky_tu.ipynb` |
| Tra cứu quá trình OCR trước khi chuyển sang Capstone | Hai notebook `OCR_Bach_...Ban_01...` |

## 2. Notebook YOLO1 và YOLO2

### Phan_tich_va_chuan_bi_du_lieu_bien_so.ipynb

[Mở notebook](https://colab.research.google.com/drive/1pqbj00RtMUQSCgYblkzjoTISLk_ddhzG)

Kiểm kê và xác định vị trí các nguồn dữ liệu; phân tích Global v13 cho YOLO1. Nội dung gồm số ảnh và khung biển số theo tập, kích thước ảnh, hình dạng vùng biển, ảnh–nhãn cần kiểm tra, trùng pixel, nhóm ảnh liên quan, ảnh đại diện và biểu đồ trước–sau theo phương án rà soát.

**Phạm vi của bản hiện tại:** các mục 2.7–2.9 vẫn trình bày phương án trước khi xuất, chưa phải số liệu của bộ YOLO1 xuất cuối. Phần YOLO2 và OCR ở cuối là nội dung định hướng cũ; không dùng phần còn nhắc VNLP làm cấu hình OCR hiện tại. Thư mục này chưa có notebook xuất YOLO1 riêng.

### Phan_tich_va_chuan_bi_YOLO2.ipynb

[Mở notebook](https://drive.google.com/file/d/1_H5itLl91S6CaZmNc1C0B5ZxHm9fOerg/view)

Phân tích riêng Roboflow OCR v1: kiểm tra danh tính nguồn, bảng lớp, ảnh–nhãn, kích thước và khung ký tự; rà soát ảnh trùng hoặc liên quan giữa các tập. Notebook có lượt thử 300 ảnh trước khi xử lý toàn bộ nguồn.

Bộ xuất YOLO2 sử dụng một lớp `char_num` để phát hiện vị trí ký tự. Nhãn ký tự gốc được bảo toàn trong gói bàn giao OCR. Notebook còn xuất ảnh đại diện, bảng thống kê và kiểm tra lại dữ liệu sau giải nén.

## 3. Notebook OCR hiện tại

### OCR_Xu_ly_Ban_04_Test_Capstone.ipynb

[Mở notebook](https://drive.google.com/file/d/1yLg95_834x-_gXzDwGntYFtrHJp3Eqa1/view)

Chuẩn bị bộ OCR hiện tại bằng cách tái sử dụng ảnh ký tự từ nguồn gộp Roboflow, Winter2897 và CCPD, đồng thời thay nguồn test cũ bằng Capstone Team 3. Quy trình bảo vệ tập test, kiểm tra trùng và quan hệ nhóm ảnh, rồi lựa chọn 5.000 ảnh train và 1.000 ảnh valid cho mỗi ký tự trong 32 lớp.

Notebook hiển thị phân bố theo lớp, tỷ trọng nguồn, kích thước, ảnh đại diện và biên bản xuất. Kết quả đã lưu ghi nhận 160.000 ảnh train, 32.000 ảnh valid và 10.620 ảnh test Capstone. Gói dữ liệu là `ocr_train5k_val1000_test_capstone.zip`, tổ chức theo `ocr_ky_tu/train/<ký tự>/`, `valid/<ký tự>/` và `test/<ký tự>/`.

**Đầu vào cần có:** pool ảnh ký tự Ban02, bộ chọn mẫu Ban03 và nguồn Capstone trên Drive. Notebook không tải lại toàn bộ nguồn hoặc cắt lại CCPD từ đầu.

### OCR_Xem_va_Nap_Ban_04_Test_Capstone.ipynb

[Mở notebook](https://drive.google.com/file/d/1D3a-a1p5bX-DqAB2YyWPV1-62yyUL4zi/view)

Đọc bảng, hình, kết quả kiểm tra giao nhau và nhận xét của Ban04 đã lưu. Đây là notebook nên mở khi chỉ cần xem kết quả OCR hiện tại.

Tùy chọn `NAP_THU = True` kiểm tra gói ZIP, giải nén và nạp thử các tập bằng DataLoader. Mặc định `NAP_THU = False` để tránh đọc gói ảnh lớn khi chỉ xem báo cáo. Notebook không cắt ảnh, chia lại tập hoặc huấn luyện mô hình.

### OCR_Test_rieng_tu_phan_du_500_moi_ky_tu.ipynb

[Mở notebook](https://drive.google.com/file/d/1Nlh7K24YyNLs5LhT-xSO8L2jUcbFg3BZ/view)

Tạo tập test riêng từ phần dữ liệu gộp chưa dùng trong train/valid Ban04. Quy trình loại các nhóm ảnh nguồn đã xuất hiện trong train/valid, sau đó đối chiếu ảnh với train, valid, test Capstone và các ảnh đang được chọn cho test mới.

Mục tiêu là 500 ảnh mỗi ký tự; riêng Q lấy toàn bộ số còn lại đạt kiểm tra. Tập này giữ riêng với test Capstone và không làm thay đổi train/valid Ban04. Gói xuất là `ocr_test_rieng_phan_du.zip`, bên trong có `ocr_ky_tu/test/<ký tự>/` cùng thông tin nhãn và truy vết.

### ocr_test_phan_du.py

[Mở tệp Python](https://drive.google.com/file/d/14Gfy19ziSnmfhzq2dm-ugVn8sEHRkZ6T/view)

Tệp mã cho nhiệm vụ tạo test phần dư: đọc nguồn, kiểm tra nhóm và ảnh trùng, chọn mẫu, đóng gói, lập bảng và biểu đồ. Đây là tệp Python, không phải notebook hoặc một bộ dữ liệu khác. Notebook test phần dư đã chứa mã xử lý nên không cần chạy riêng tệp này để xem kết quả.

## 4. Notebook OCR lưu lịch sử

### OCR_Bach_Qua_trinh_xu_ly_Ban_01.ipynb

[Mở notebook](https://colab.research.google.com/drive/1flGmawu5TpiKcHsYf8vw07Y88nlSnsEc)

Lưu quá trình kiểm tra nguồn, thử và điều chỉnh cách định vị ký tự, lọc chất lượng, chạy toàn nguồn, chia nhóm và xuất OCR Ban01. Bản này còn sử dụng VNLP cho test; số liệu không thay thế kết quả OCR Ban04.

Notebook được giữ để truy vết phương pháp và các bước kiểm chứng. **Không chọn “Chạy tất cả”** vì có nhiều ô lịch sử phụ thuộc checkpoint và mã xử lý bên ngoài, có thể chạy lại bước nặng hoặc ghi lại kết quả cũ.

### OCR_Bach_Ban_01_Xem_va_Nap.ipynb

[Mở notebook](https://colab.research.google.com/drive/1cb4gUOjz5X_cx43C_vbpXDy4nVAu-q4y)

Đọc báo cáo, ảnh đại diện, phân bố ký tự và kết quả kiểm tra của OCR Ban01; hỗ trợ kiểm tra ảnh trong các gói đã bàn giao. Đây là bản xem kết quả lịch sử, vẫn dùng thiết kế test VNLP và chưa áp dụng cách chọn mẫu cuối của Ban04.

Khi cần kết quả OCR hiện tại, dùng `OCR_Xem_va_Nap_Ban_04_Test_Capstone.ipynb`.

## 5. Cách mở và sử dụng

1. Mở notebook phù hợp với công việc, kết nối Drive và kiểm tra đường dẫn dự án. Vị trí lối tắt trên Drive có thể khác nhau giữa các tài khoản.
2. Với notebook có `CHE_DO`, giữ `xem_bao_cao` khi chỉ đọc kết quả. Chế độ này sử dụng bảng và hình đã lưu, không tự quét lại dữ liệu để bù kết quả thiếu.
3. Chỉ chọn `xu_ly_du_lieu` khi cần tính lại hoặc xuất bộ dữ liệu; đọc đầu vào và tùy chọn xuất của đúng notebook trước khi chạy.
4. Kết quả dữ liệu nằm trong `02_Du_lieu_huan_luyen`, bảng và biểu đồ trong `03_Bao_cao`, ảnh mẫu trong `04_Anh_dai_dien`. Notebook không thay thế các gói dữ liệu và báo cáo đi kèm.

Sự tách biệt được kiểm tra theo mã ảnh, pixel và các quan hệ nhóm nhận diện được; không đồng nghĩa đã xác định đầy đủ danh tính mọi phương tiện. Test Capstone và test phần dư cần được đánh giá riêng.
