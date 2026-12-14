
"""ResNet50 feature extractor + Linear SVM character classifier."""

from pathlib import Path
import json
import os

import cv2
import joblib
import numpy as np
import torch
from torch import nn
import timm


# ============================================================
# 1. ACTIVATION
# ============================================================

def activation(name: str):
    if name == "relu":
        return nn.ReLU()

    if name == "gelu":
        return nn.GELU()

    raise ValueError(
        f"Unsupported classifier activation: {name}"
    )


# ============================================================
# 2. PROJECTION
# ============================================================

class Projection(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Conv2d(
                2048,
                256,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            activation(config["projection_activation"])
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, image):

        return self.pool(
            self.projection(image)
        ).flatten(1)


# ============================================================
# 3. RESNET50 FEATURE EXTRACTOR
# ============================================================

class CharacterNetwork(nn.Module):

    def __init__(self, config):
        super().__init__()

        # Giữ nguyên kiến trúc ResNet từ mô hình Kaggle.
        self.backbone = timm.create_model(
            config["architecture"],
            pretrained=False,
            in_chans=1,
            num_classes=0,
            global_pool="",
            drop_path_rate=0.3
        )

        self.proj = Projection(config)

        # Giữ các layer classifier cũ để load checkpoint
        # ResNet đầy đủ bằng strict=True.
        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            activation(config["classifier_activation"]),
            nn.Dropout(0.3),
            nn.Linear(
                256,
                len(config["class_names"])
            )
        )

    def extract_features(self, image):

        feature = self.backbone(image)

        if feature.ndim != 4:
            raise ValueError(
                "ResNet backbone must return a 4D feature map."
            )

        # Feature vector 256 chiều.
        return self.proj(feature)

    def forward(self, image):

        features = self.extract_features(image)

        return self.classifier(
            self.dropout(features)
        )


# ============================================================
# 4. CHARACTER CLASSIFIER: RESNET50 + LINEAR SVM
# ============================================================

class CharacterClassifier:

    def __init__(
        self,
        weights: Path,
        device: str,
        svm_weights: Path = None
    ):

        base_dir = Path(__file__).resolve().parent

        # ----------------------------------------------------
        # Load model configuration
        # ----------------------------------------------------

        config_path = base_dir / "model_config.json"

        self.config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        requested_size = int(
            os.getenv(
                "CHARACTER_SIZE",
                self.config["input_size"]
            )
        )

        if requested_size != self.config["input_size"]:
            raise ValueError(
                f"CHARACTER_SIZE phải là "
                f"{self.config['input_size']} "
                f"để khớp mô hình đã huấn luyện."
            )

        self.device = torch.device(device)

        # ----------------------------------------------------
        # Load ResNet50 checkpoint
        # ----------------------------------------------------

        self.model = CharacterNetwork(
            self.config
        )

        checkpoint = torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        )

        # Hỗ trợ checkpoint lưu dưới dạng state_dict.
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

        # Xử lý checkpoint DataParallel.
        if checkpoint and all(
            key.startswith("module.")
            for key in checkpoint.keys()
        ):
            checkpoint = {
                key.replace("module.", "", 1): value
                for key, value in checkpoint.items()
            }

        self.model.load_state_dict(
            checkpoint,
            strict=True
        )

        self.model.to(self.device)
        self.model.eval()

        # ----------------------------------------------------
        # Load Linear SVM
        # ----------------------------------------------------

        if svm_weights is None:
            svm_weights = (
                base_dir
                / "weights"
                / "linear_svm.joblib"
            )

        svm_weights = Path(svm_weights)

        if not svm_weights.is_absolute():
            svm_weights = base_dir / svm_weights

        if not svm_weights.exists():
            raise FileNotFoundError(
                f"Không tìm thấy SVM weights: {svm_weights}"
            )

        self.svm = joblib.load(svm_weights)

        if not hasattr(self.svm, "predict"):
            raise TypeError(
                "SVM checkpoint không có phương thức predict()."
            )

        if not hasattr(self.svm, "classes_"):
            raise ValueError(
                "SVM checkpoint không chứa classes_."
            )

        if not hasattr(self.svm, "n_features_in_"):
            raise ValueError(
                "Không xác định được số chiều feature đầu vào của SVM."
            )

        if self.svm.n_features_in_ != 256:
            raise ValueError(
                f"SVM yêu cầu {self.svm.n_features_in_} "
                f"features, nhưng ResNet xuất ra 256."
            )

        # ----------------------------------------------------
        # Validate classes
        # ----------------------------------------------------

        self.class_names = self.config["class_names"]

        self.svm_classes = np.asarray(
            self.svm.classes_
        )

        if len(self.svm_classes) != len(self.class_names):
            raise ValueError(
                "Số lớp SVM không khớp class_names."
            )

        self.label_to_name = {}

        for label in self.svm_classes:

            if isinstance(
                label,
                (int, np.integer)
            ):

                index = int(label)

                if not 0 <= index < len(self.class_names):
                    raise ValueError(
                        f"SVM label không hợp lệ: {label}"
                    )

                self.label_to_name[label] = (
                    self.class_names[index]
                )

            else:

                label_text = str(label)

                if label_text not in self.class_names:
                    raise ValueError(
                        f"SVM label không có trong class_names: "
                        f"{label_text}"
                    )

                self.label_to_name[label] = label_text

        self.training_config_verified = bool(
            self.config.get(
                "training_config_verified",
                False
            )
        )

    # ========================================================
    # 5. WARNINGS
    # ========================================================

    @property
    def warnings(self):

        if self.training_config_verified:
            return []

        return [
            "Đã đối chiếu kiến trúc ResNet và tiền xử lý "
            "ảnh 128x128 theo notebook huấn luyện. "
            "Cần xác minh cách tạo crop và feature dùng "
            "để huấn luyện SVM."
        ]

    # ========================================================
    # 6. IMAGE PREPROCESSING
    # ========================================================

    def prepare(self, crop):

        if crop is None or crop.size == 0:
            raise ValueError(
                "Ảnh ký tự đầu vào không hợp lệ."
            )

        if crop.ndim == 3:

            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY
            )

        elif crop.ndim == 2:

            gray = crop

        else:

            raise ValueError(
                "Định dạng ảnh ký tự không hợp lệ."
            )

        height, width = gray.shape

        # Padding nền trắng.
        side = max(height, width) + 4

        padded = np.full(
            (side, side),
            255,
            dtype=np.uint8
        )

        y = (side - height) // 2
        x = (side - width) // 2

        padded[
            y:y + height,
            x:x + width
        ] = gray

        size = self.config["input_size"]

        interpolation = (
            cv2.INTER_AREA
            if side > size
            else cv2.INTER_CUBIC
        )

        resized = cv2.resize(
            padded,
            (size, size),
            interpolation=interpolation
        )

        normalized = (
            resized.astype(np.float32) / 255.0
            - self.config["mean"]
        ) / self.config["std"]

        return torch.from_numpy(
            normalized
        ).unsqueeze(0)

    # ========================================================
    # 7. FEATURE EXTRACTION
    # ========================================================

    @torch.inference_mode()
    def extract_features(self, crops):

        if not crops:
            return np.empty(
                (0, 256),
                dtype=np.float32
            )

        features_list = []

        for start in range(0, len(crops), 64):

            batch_crops = crops[
                start:start + 64
            ]

            batch = torch.stack([
                self.prepare(crop)
                for crop in batch_crops
            ]).to(self.device)

            features = self.model.extract_features(
                batch
            )

            features_list.append(
                features.cpu().numpy().astype(
                    np.float32
                )
            )

        return np.concatenate(
            features_list,
            axis=0
        )

    # ========================================================
    # 8. SVM PREDICTION
    # ========================================================

    def predict(self, crops):

        if not crops:
            return []

        # ResNet50 feature extraction.
        features = self.extract_features(
            crops
        )

        # Linear SVM classification.
        predictions = self.svm.predict(
            features
        )

        decision_scores = self.svm.decision_function(
            features
        )

        # LinearSVC đa lớp thường trả về ma trận (N, C).
        if decision_scores.ndim == 1:
            decision_scores = decision_scores.reshape(
                -1, 1
            )

        outputs = []

        for i, label in enumerate(predictions):

            character = self.label_to_name[label]

            class_position = np.where(
                self.svm_classes == label
            )[0][0]

            score = float(
                decision_scores[i, class_position]
            )

            # Giữ nguyên cấu trúc output cũ:
            # (character, score)
            outputs.append(
                (character, score)
            )

        return outputs
