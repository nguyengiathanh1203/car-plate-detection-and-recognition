# Huấn luyện và đánh giá mô hình

Thư mục này lưu các notebook phục vụ huấn luyện, tinh chỉnh và so sánh các mô hình trong hệ thống nhận diện biển số xe.

Các notebook được chạy trên Kaggle hoặc Colab; khi chạy lại cần tự kiểm tra và điều chỉnh đường dẫn dữ liệu, tên bộ dữ liệu hoặc tên checkpoint cho phù hợp với tài khoản của bạn. Kết quả huấn luyện cuối cùng được lưu trong `backend/models/` và `results/` của repository.

## Các notebook và notebook Kaggle

| Nhiệm vụ | Notebook trong thư mục | Notebook Kaggle |
| --- | --- | --- |
| Phát hiện biển số bằng YOLO | `plate-detection.ipynb` | [Plate detection](https://www.kaggle.com/code/giathnhnguyn1203/plate-detection) |
| Phát hiện ký tự bằng YOLO | `char-num-detection.ipynb` | [Char num detection](https://www.kaggle.com/code/giathnhnguyn1203/char-num-detection) |
| Phân loại ký tự bằng ResNet custom | `resnet-basic.ipynb` | [ResNet custom classifier](https://www.kaggle.com/code/nguyentunkit/resnet-basic-9e7f0a?scriptVersionId=373075087) |
| So sánh ResNet50, Linear SVM, Logistic Regression và XGBoost | `resnet-and-linearSVM-XGBoost-Logistic Regression.ipynb` | Chạy từ notebook trong repository |
| Phân loại ký tự bằng HRNet | `hrnet-basic-for-ocr.ipynb` | [HRNet basic for OCR](https://www.kaggle.com/code/bachkhi29/hrnet-basic-for-ocr) |
| Phân loại ký tự bằng ViT 16 Patch | `vit-16patch-small.ipynb` | [ViT 16 Patch small fine-tuning](https://www.kaggle.com/code/nguyentunkit/vit-16patch-small-full-fine-tuning-91443b) |
| Phân loại ký tự bằng Swin Transformer | `swin-for-ocr.ipynb` | [Swin for OCR](https://www.kaggle.com/code/nguyentunkit/swin-for-ocr-f5d549) |
| Tăng cường dữ liệu | `agumentation.ipynb` | Chạy từ notebook trong repository |

## Phát hiện biển số

Notebook `plate-detection.ipynb` huấn luyện mô hình YOLO để phát hiện vùng biển số trong ảnh. Kết quả đầu ra là ảnh huấn luyện/validation, chỉ số đánh giá và trọng số mô hình YOLO.

Trọng số được ứng dụng sử dụng:

```text
backend/models/plate_detector.pt
```

Biểu đồ và báo cáo huấn luyện trong thư mục kết quả:

```text
results/plate_detector_training_metrics.jpg
results/plate_detector_training_metrics_compact.jpg
```

## Phát hiện ký tự

Notebook `char-num-detection.ipynb` huấn luyện mô hình YOLO để phát hiện từng ký tự trong vùng biển số. Mô hình chỉ tìm vị trí ký tự; bước phân loại ký tự được thực hiện bởi mô hình OCR riêng.

Trọng số được ứng dụng sử dụng:

```text
backend/models/character_detector.pt
```

## Phân loại ký tự OCR

Các notebook OCR huấn luyện hoặc đánh giá mô hình phân loại ký tự cho 32 lớp, bao gồm chữ số và chữ cái tiếng Việt trong bộ ký tự của dự án.

- `resnet-basic.ipynb`: ResNet custom và có thể xuất trọng số phân loại tốt nhất.
- `resnet-and-linearSVM-XGBoost-Logistic Regression.ipynb`: so sánh ResNet50 + Custom Classifier, Linear SVM, Logistic Regression và XGBoost.
- `hrnet-basic-for-ocr.ipynb`: HRNet cho OCR ký tự.
- `vit-16patch-small.ipynb`: ViT 16 Patch nhỏ đã tinh chỉnh.
- `swin-for-ocr.ipynb`: Swin Transformer cho OCR ký tự.
- `agumentation.ipynb`: thử nghiệm tiền xử lý hoặc tăng cường dữ liệu.

Trọng số OCR đang được ứng dụng sử dụng:

```text
backend/models/resnet_training/best_model.pth
```

Trọng số khác hoặc checkpoint trung gian do notebook xuất có thể được lưu thêm trong thư mục huấn luyện ngoài repository tùy theo cấu hình chạy.

## Đầu ra trong thư mục `results/`

Thư mục `results/` lưu các biểu đồ và ảnh minh họa đã tạo từ quá trình huấn luyện hoặc ứng dụng.

| Tệp | Nội dung |
| --- | --- |
| `architecture.png`, `recognition_pipeline_architecture.jpg` | Kiến trúc hệ thống và pipeline nhận diện. |
| `plate_detector_training_metrics.jpg`, `plate_detector_training_metrics_compact.jpg` | Các chỉ số huấn luyện và validation của mô hình phát hiện biển số. |
| `resnet_character_training_metrics.png` | Đường loss và accuracy trong huấn luyện mô hình ký tự ResNet. |
| `resnet50_classifier_test_confusion_matrix.png`, `resnet_classifier_test_confusion_matrix.jpg` | Ma trận nhầm lẫn của mô hình ResNet50 phân loại ký tự. |
| `resnet50_linear_svm_test_confusion_matrix.jpg` | Ma trận nhầm lẫn của cấu hình ResNet50 kết hợp Linear SVM. |
| `linear_svm_test_confusion_matrix.png` | Ma trận nhầm lẫn của Linear SVM. |
| `logistic_regression_test_confusion_matrix.png` | Ma trận nhầm lẫn của Logistic Regression. |
| `xgboost_test_confusion_matrix.png` | Ma trận nhầm lẫn của XGBoost. |
| `hrnet_character_training_metrics.png` | Đường loss, accuracy hoặc các chỉ số huấn luyện của HRNet. |
| `hrnet_character_no_cbam_test_confusion_matrix.jpg`, `hrnet_character_no_cbam_test_confusion_matrix.png` | Ma trận nhầm lẫn trên tập test của HRNet không CBAM. |
| `vit_16_patch_training_metrics.png`, `vit_16_patch_character_test_confusion_matrix.jpg` | Chỉ số huấn luyện và ma trận nhầm lẫn của ViT 16 Patch. |
| `swin_t_character_training_metrics.png`, `swin_t_character_test_confusion_matrix.jpg` | Chỉ số huấn luyện và ma trận nhầm lẫn của Swin Transformer. |
| `character_model_accuracy_and_f1_comparison.jpg` | So sánh accuracy và macro F1 giữa các mô hình ký tự. |
| `model_comparison_macro_f1.png` | So sánh macro F1 giữa các mô hình. |
| `model_comparison_inference_time.png` | So sánh thời gian suy luận giữa các mô hình. |
| `model_comparison_model_size.png` | So sánh kích thước mô hình. |
| `model_comparison_optimization_cost.png` | So sánh chi phí tối ưu hóa hoặc huấn luyện của các mô hình. |
| `ocr-car.png`, `ocr-motorbike.png` | Ví dụ kết quả OCR trên ảnh xe ô tô và xe máy. |
| `recognition_app_empty_state.png` | Giao diện ứng dụng ở trạng thái chưa có kết quả. |
| `recognition_app_demo_one_plate.jpg`, `recognition_app_demo_sports_car.jpg`, `recognition_app_multiple_plates.png` | Ảnh minh họa demo nhận diện với các tình huống khác nhau. |

Tên mô hình trong biểu đồ có thể không khớp hoàn toàn với tên notebook nếu kết quả được tổng hợp sau khi đổi tên thí nghiệm. Các file checkpoint `.pth` hoặc `.pt` là đầu ra trọng số; các file `.jpg` và `.png` trong `results/` chủ yếu là đầu ra trực quan để trình bày kết quả.

## Cách chạy lại notebook

1. Clone repository:

```bash
git clone https://github.com/nguyengiathanh1203/car-plate-detection-and-recognition.git
cd car-plate-detection-and-recognition
```

2. Mở một notebook trong thư mục `notebook/Training/` bằng Jupyter, VS Code, Colab hoặc Kaggle.
3. Kiểm tra đường dẫn dataset, thư mục lưu checkpoint và thư mục xuất biểu đồ ở đầu notebook.
4. Chạy từ trên xuống dưới. Chú ý các ô cần tải dữ liệu hoặc yêu cầu key Kaggle.
5. Sau khi huấn luyện, sao chép trọng số cần sử dụng vào đúng thư mục trong `backend/models/`.
6. Sao chép biểu đồ và ảnh kết quả vào `results/` nếu muốn lưu cùng repository để phục vụ báo cáo.

Không cần chạy lại notebook huấn luyện để khởi chạy ứng dụng. Sau khi clone, ứng dụng có thể sử dụng trực tiếp ba trọng số trong `backend/models/` đã được lưu trong repository.