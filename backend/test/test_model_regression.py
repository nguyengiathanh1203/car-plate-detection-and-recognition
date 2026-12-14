"""Real-weight regression cases supplied by the user; not a dataset benchmark."""
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
from backend.src.pipeline import RecognitionEngine
from backend.src.preprocessing import load_image

SAMPLES = Path(__file__).resolve().parents[2] / "samples" / "images"


@pytest.fixture(scope="module")
def engine():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    model = RecognitionEngine()
    yield model
    del model
    torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("filename, expected_lines", [
    ("motorbike_59U1_99271.jpg", ["59U1", "99271"]),
    ("car_36A_38587.png", ["36A38587"]),
])
def test_user_plate_readings(engine, filename, expected_lines):
    detections = engine.detect(load_image(SAMPLES / filename))
    assert detections, "No plate detected in regression image"
    primary = max(detections, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
    assert primary["lines"] == expected_lines
    assert [c["label"] for c in primary["characters"]] == list("".join(expected_lines))
    assert 0 <= primary["confidence"] <= 1
    assert primary["confidence"] == pytest.approx(primary["detection_confidence"] * primary["recognition_confidence"], abs=.0002)
    assert all(0 <= character["confidence"] <= 1 for character in primary["characters"])
    x1, y1, x2, y2 = primary["crop_bbox"]
    assert primary["_crop"].shape[:2] == (y2 - y1, x2 - x1)
    left, top, right, bottom = primary["bbox"]
    assert x1 <= left < right <= x2
    assert y1 <= top < bottom <= y2
    assert primary["polygon"] is not None
    assert len(primary["polygon"]) == 4
    outline_area = abs(cv2.contourArea(np.array(primary["polygon"], dtype=np.float32)))
    assert outline_area < (x2 - x1) * (y2 - y1)
