"""ResNet classifier matching the user's Kaggle training model and forward."""
from pathlib import Path
import json
import os
import cv2
import numpy as np
import torch
from torch import nn
import timm


def activation(name: str):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported classifier activation: {name}")


class Projection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projection = nn.Sequential(nn.Conv2d(2048, 256, 1, bias=False),
                                        nn.BatchNorm2d(256), activation(config["projection_activation"]))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, image):
        return self.pool(self.projection(image)).flatten(1)


class CharacterNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Local trained weights replace every parameter; do not download ImageNet weights.
        self.backbone = timm.create_model(config["architecture"], pretrained=False,
                                         in_chans=1, num_classes=0, global_pool="",
                                         drop_path_rate=.3)
        self.proj = Projection(config)
        self.dropout = nn.Dropout(.3)
        self.classifier = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256),
                                        activation(config["classifier_activation"]), nn.Dropout(.3),
                                        nn.Linear(256, len(config["class_names"])))

    def forward(self, image):
        feature = self.backbone(image)
        if feature.ndim != 4:
            raise ValueError("ResNet backbone must return a 4D feature map.")
        return self.classifier(self.dropout(self.proj(feature)))


class CharacterClassifier:
    def __init__(self, weights: Path, device: str):
        self.config = json.loads(Path(__file__).with_name("model_config.json").read_text(encoding="utf-8"))
        requested_size = int(os.getenv("CHARACTER_SIZE", self.config["input_size"]))
        if requested_size != self.config["input_size"]:
            raise ValueError(f"CHARACTER_SIZE phải là {self.config['input_size']} để khớp mô hình đã huấn luyện.")
        self.device = torch.device(device)
        self.model = CharacterNetwork(self.config)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        # Fail loudly on incompatible/missing parameters instead of partial loading.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @property
    def warnings(self):
        if self.config["training_config_verified"]:
            return []
        return ["Đã đối chiếu ResNet/forward, ReLU, ảnh 128×128 và chuẩn hóa theo notebook huấn luyện. "
                "Cách tạo ảnh ký tự từ vùng crop vẫn cần đối chiếu với bước chuẩn bị dataset; "
                "chưa đánh giá độ chính xác trên tập kiểm thử đầy đủ."]

    def prepare(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        side = max(height, width) + 4
        padded = np.full((side, side), 255, np.uint8)
        y, x = (side - height) // 2, (side - width) // 2
        padded[y:y + height, x:x + width] = gray
        size = self.config["input_size"]
        resized = cv2.resize(padded, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)
        normalized = (resized.astype(np.float32) / 255 - self.config["mean"]) / self.config["std"]
        return torch.from_numpy(normalized).unsqueeze(0)

    @torch.inference_mode()
    def predict(self, crops):
        if not crops:
            return []
        outputs = []
        for start in range(0, len(crops), 64):
            batch = torch.stack([self.prepare(crop) for crop in crops[start:start + 64]]).to(self.device)
            scores, indices = self.model(batch).softmax(-1).max(-1)
            outputs.extend((self.config["class_names"][index], float(score))
                           for index, score in zip(indices.cpu().tolist(), scores.cpu().tolist()))
        return outputs
