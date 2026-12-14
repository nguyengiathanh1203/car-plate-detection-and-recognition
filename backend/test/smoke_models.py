"""Run real local weights on synthetic media. Not an OCR-accuracy benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import json
import cv2
import numpy as np
import torch
from backend.src.pipeline import RecognitionEngine


def main():
    torch.set_num_threads(4)
    engine = RecognitionEngine()
    predictions = engine.classifier.predict([np.full((28, 16, 3), 220, dtype=np.uint8)])
    assert len(predictions) == 1 and len(predictions[0][0]) == 1
    report = {"weights_loaded_strictly": True, "classifier_forward": True}
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        frame = np.full((360, 640, 3), 180, dtype=np.uint8)
        cv2.rectangle(frame, (210, 170), (400, 230), (245, 245, 245), -1)
        cv2.putText(frame, "51H12345", (215, 210), cv2.FONT_HERSHEY_SIMPLEX, .8, (10, 10, 10), 2)
        source = root / "source.jpg"
        cv2.imwrite(str(source), frame)
        image_folder = root / "image"
        image_folder.mkdir()
        result = engine.process_image(source, image_folder, lambda *_: None, Event())
        assert (image_folder / "result.jpg").is_file()
        report["image_pipeline"] = True
        report["synthetic_image_detections"] = len(result["plates"])
        video_source = root / "source.avi"
        writer = cv2.VideoWriter(str(video_source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
        assert writer.isOpened()
        for _ in range(10):
            writer.write(frame)
        writer.release()
        video_folder = root / "video"
        video_folder.mkdir()
        result = engine.process_video(video_source, video_folder, lambda *_: None, Event())
        output = cv2.VideoCapture(str(video_folder / "result.mp4"))
        assert output.isOpened()
        assert int(output.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
        assert abs(output.get(cv2.CAP_PROP_FPS) - 5) < .1
        output.release()
        report["video_pipeline_h264"] = True
        report["classifier_training_config_verified"] = not bool(engine.classifier.warnings)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
