"""YOLO plate -> enhancement -> YOLO characters -> classifier -> coordinate sorting."""
from pathlib import Path
from threading import Event
import math
import os
import cv2
import numpy as np
# Runtime must never auto-install optional packages while a job is processing.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import patches
# Undo Ultralytics' lazy pi-heif patch on PIL.Image.open, which raises ModuleNotFoundError on corrupt uploads.
Image.open = getattr(patches, "_image_open", Image.open)
from .classifier import CharacterClassifier
from .config import settings
from .plate_assembly import assemble_plate, VideoPlateIndex
from .preprocessing import load_image, crop_box, enhance_plate, write_image, annotate, plate_geometry
from .errors import ProcessingCancelled


class RecognitionEngine:
    def __init__(self):
        self.plate_detector = YOLO(str(settings.models_dir / "plate_detector.pt"))
        self.character_detector = YOLO(str(settings.models_dir / "character_detector.pt"))
        self.classifier = CharacterClassifier(settings.models_dir / "resnet_training/best_model.pth", settings.device)

    def detect(self, frame: np.ndarray) -> list[dict]:
        result = self.plate_detector.predict(frame, conf=settings.plate_confidence,
                                             device=settings.device, verbose=False, max_det=50)[0]
        detections = []
        # Stable ordering for an image: top to bottom, then left to right.
        boxes = sorted(result.boxes, key=lambda b: (int(float(b.xyxy[0][1]) / 50), float(b.xyxy[0][0])))
        for box in boxes:
            detector_box = box.xyxy[0].cpu().tolist()
            crop, crop_bbox = crop_box(frame, detector_box)
            if not crop.size or min(crop.shape[:2]) < 5:
                continue
            enhanced = enhance_plate(crop)
            chars = self.character_detector.predict(enhanced, conf=settings.character_confidence,
                                                       device=settings.device, verbose=False, max_det=16,
                                                       agnostic_nms=True, iou=.4)[0]
            entries, char_crops = [], []
            for char_box in chars.boxes:
                char_crop, coordinates = crop_box(enhanced, char_box.xyxy[0].cpu().tolist(), padding=.02)
                if char_crop.size:
                    entries.append({"bbox": coordinates, "detection_confidence": round(float(char_box.conf[0]), 4)})
                    char_crops.append(char_crop)
            classified = self.classifier.predict(char_crops)
            for entry, (label, confidence) in zip(entries, classified):
                entry.update(label=label, confidence=round(confidence, 4))
            assembled = assemble_plate(entries)
            detector_score = float(box.conf[0])
            character_score = float(np.mean([c[1] for c in classified])) if classified else 0
            score = detector_score * character_score
            detections.append({"id": len(detections) + 1, **plate_geometry(frame, detector_box, assembled["characters"]),
                               "crop_bbox": crop_bbox, "crop_url": "", "confidence": round(score, 4),
                               "detection_confidence": round(detector_score, 4),
                               "recognition_confidence": round(character_score, 4),
                               **assembled, "_crop": crop})
        return detections

    def process_image(self, source: Path, folder: Path, update, cancel: Event):
        update(5, "Đang đọc ảnh…")
        frame = load_image(source)
        if cancel.is_set():
            raise ProcessingCancelled()
        update(15, "Đang phát hiện biển số và nhận diện ký tự…")
        detections = self.detect(frame)
        if cancel.is_set():
            raise ProcessingCancelled()
        for detection in detections:
            name = f'plate-{detection["id"]}.jpg'
            write_image(folder / name, detection.pop("_crop"))
            detection["crop_url"] = f"/media/{folder.name}/{name}"
        write_image(folder / "source.jpg", frame)
        write_image(folder / "result.jpg", annotate(frame, detections))
        update(95, "Đang hoàn tất kết quả…")
        return {"kind": "image", "width": frame.shape[1], "height": frame.shape[0],
                "media_url": f"/media/{folder.name}/source.jpg",
                "download_url": f"/media/{folder.name}/result.jpg", "plates": detections,
                "warnings": self.classifier.warnings}

    def process_video(self, source: Path, folder: Path, update, cancel: Event):
        import imageio_ffmpeg
        capture = cv2.VideoCapture(str(source))
        writer = None
        try:
            if not capture.isOpened():
                raise ValueError("Không đọc được video. Vui lòng thử video MP4 mã hóa H.264.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not math.isfinite(fps) or fps <= 0 or fps > 240 or total <= 0:
                raise ValueError("Video không có thông tin thời lượng hoặc tốc độ khung hình hợp lệ.")
            if total / fps > settings.max_video_seconds:
                raise ValueError(f"Video vượt quá {settings.max_video_seconds // 60} phút. Vui lòng cắt ngắn video.")
            stride = max(1, round(fps / max(.1, settings.video_inference_fps)))
            sample_fps = fps / stride
            index = VideoPlateIndex(1 / sample_fps)
            frame_number, written = 0, 0
            dimensions = None
            while True:
                if cancel.is_set():
                    raise ProcessingCancelled()
                success, frame = capture.read()
                if not success:
                    break
                if frame_number % stride:
                    frame_number += 1
                    continue
                timestamp = frame_number / fps
                if timestamp > settings.max_video_seconds:
                    raise ValueError("Video vượt giới hạn thời lượng cho phép.")
                factor = min(1., 1280 / max(frame.shape[:2]))
                width = max(2, int(frame.shape[1] * factor) // 2 * 2)
                height = max(2, int(frame.shape[0] * factor) // 2 * 2)
                frame = cv2.resize(frame, (width, height))
                if writer is None:
                    dimensions = (width, height)
                    writer = imageio_ffmpeg.write_frames(str(folder / "result.mp4"), dimensions,
                        fps=sample_fps, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                        macro_block_size=1, ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
                    writer.send(None)
                detections = self.detect(frame)
                for detection in detections:
                    crop = detection.pop("_crop")
                    record, better = index.add(detection, timestamp)
                    name = f'plate-{record["id"]}.jpg'
                    if better:
                        write_image(folder / name, crop)
                        record["crop_url"] = f"/media/{folder.name}/{name}"
                    detection["id"] = record["id"]
                annotated = annotate(frame, detections)
                writer.send(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB).tobytes())
                written += 1
                update(min(98, frame_number / total * 100),
                       f"Đang xử lý video: {timestamp:.1f}/{total / fps:.1f} giây · {len(index.records)} kết quả")
                frame_number += 1
            if written == 0:
                raise ValueError("Video không có khung hình đọc được.")
            if frame_number < total * .95:
                raise ValueError("Video bị lỗi hoặc chưa đọc hết khung hình. Vui lòng kiểm tra tệp gốc.")
            writer.close()
            writer = None
            warnings = self.classifier.warnings + [
                f"Video được phân tích khoảng {sample_fps:.1f} khung hình/giây. Biển số xuất hiện rất nhanh có thể bị bỏ sót. "
                "Video kết quả không có âm thanh. Các chuỗi giống nhau được gộp; đây không phải số lượng xe."]
            return {"kind": "video", "width": dimensions[0], "height": dimensions[1],
                    "duration": total / fps, "sample_fps": sample_fps,
                    "media_url": f"/media/{folder.name}/result.mp4",
                    "download_url": f"/media/{folder.name}/result.mp4", "plates": index.records,
                    "warnings": warnings}
        finally:
            capture.release()
            if writer is not None:
                writer.close()
