"""Paths and conservative defaults for the web inference backend."""
from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "backend" / "models"))


@dataclass(frozen=True)
class Settings:
    models_dir: Path = DEFAULT_MODELS_DIR
    plate_weights: Path = Path(os.getenv("PLATE_MODEL_PATH", DEFAULT_MODELS_DIR / "plate_detector.pt"))
    character_weights: Path = Path(os.getenv("CHARACTER_MODEL_PATH", DEFAULT_MODELS_DIR / "character_detector.pt"))
    classifier_weights: Path = Path(
        os.getenv("CLASSIFIER_MODEL_PATH", DEFAULT_MODELS_DIR / "resnet_training" / "best_model.pth")
    )
    runtime_dir: Path = ROOT / ".runtime"
    frontend_dir: Path = ROOT / "frontend"
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
    max_video_seconds: int = int(os.getenv("MAX_VIDEO_SECONDS", "600"))
    video_inference_fps: float = float(os.getenv("VIDEO_INFERENCE_FPS", "5"))
    device: str = os.getenv("MODEL_DEVICE", "cpu")
    plate_confidence: float = float(os.getenv("PLATE_CONFIDENCE", "0.3"))
    character_confidence: float = float(os.getenv("CHARACTER_CONFIDENCE", "0.25"))
    retention_hours: int = 24

    @property
    def weight_files(self) -> tuple[Path, Path, Path]:
        return (self.plate_weights, self.character_weights, self.classifier_weights)


settings = Settings()
