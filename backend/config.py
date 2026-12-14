"""Paths and conservative defaults for the local application."""
from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    models_dir: Path = ROOT / "backend" / "models"
    runtime_dir: Path = ROOT / ".runtime"
    frontend_dir: Path = ROOT / "frontend"
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
    max_video_seconds: int = int(os.getenv("MAX_VIDEO_SECONDS", "600"))
    video_inference_fps: float = float(os.getenv("VIDEO_INFERENCE_FPS", "5"))
    device: str = os.getenv("MODEL_DEVICE", "cpu")
    plate_confidence: float = float(os.getenv("PLATE_CONFIDENCE", "0.3"))
    character_confidence: float = float(os.getenv("CHARACTER_CONFIDENCE", "0.25"))
    retention_hours: int = 24


settings = Settings()
