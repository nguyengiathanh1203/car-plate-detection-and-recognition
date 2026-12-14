from io import BytesIO
import time
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from backend.src.plate_assembly import assemble_plate, VideoPlateIndex
from backend.src.preprocessing import load_image, crop_box, plate_geometry
from backend.src.main import app


def character(label, x, y, width=10, height=20):
    return {"label": label, "bbox": [x, y, x + width, y + height], "confidence": .9}


def test_two_rows_sort_spatially_not_alphabetically():
    characters = [character("2", 20, 32), character("X", 35, 0), character("5", 0, 0),
                  character("1", 0, 32), character("9", 16, 0), character("3", 40, 32)]
    result = assemble_plate(characters)
    assert result["lines"] == ["59X", "123"]
    assert result["text"] == "59X 123"


def test_tilted_single_row_is_not_split():
    characters = [character(label, index * 18, index * 2) for index, label in enumerate("51H12345")]
    assert assemble_plate(characters[::-1])["lines"] == ["51H12345"]


def test_empty_character_detections_have_no_fake_plate():
    assert assemble_plate([]) == {"text": "", "lines": [], "characters": []}


def detection(text="51H12345", confidence=.8):
    return {"text": text, "lines": [text], "characters": [], "confidence": confidence,
            "bbox": [0, 0, 100, 40], "crop_url": "/example.jpg"}


def test_video_exact_grouping_separate_intervals_and_better_crop():
    index = VideoPlateIndex(.2)
    index.add(detection(), 1)
    index.add(detection(confidence=.9), 1.2)
    index.add(detection(), 4)
    index.add(detection("51H12346"), 4)
    assert len(index.records) == 2
    record = index.records[0]
    assert record["intervals"] == [{"start": 1, "end": 1.2}, {"start": 4, "end": 4}]
    assert record["observations"] == 3
    assert record["confidence"] == .9


def test_unreadable_regions_not_grouped_into_one_plate():
    index = VideoPlateIndex(.2)
    index.add(detection(""), 0)
    index.add(detection(""), .2)
    assert len(index.records) == 2


def test_video_best_confidence_keeps_matching_crop_and_outline():
    index = VideoPlateIndex(.2)
    first = {**detection(confidence=.6), "polygon": [[0, 0], [90, 0], [90, 30], [0, 30]],
             "crop_bbox": [0, 0, 100, 40], "detection_confidence": .7,
             "recognition_confidence": .8571, "geometry_source": "contour"}
    best = {**detection(confidence=.9), "polygon": [[10, 10], [95, 12], [93, 36], [8, 34]],
            "crop_bbox": [5, 5, 100, 40], "crop_url": "/best.jpg", "detection_confidence": .95,
            "recognition_confidence": .9474, "geometry_source": "characters"}
    index.add(first, 0)
    index.add(best, .2)
    record, improved = index.add(first, .4)
    assert not improved
    assert record["confidence"] == .9
    assert record["crop_url"] == "/best.jpg"
    assert record["polygon"] == best["polygon"]
    assert record["geometry_source"] == "characters"


def test_crop_clips_coordinates_and_image_validation(tmp_path):
    frame = np.zeros((30, 60, 3), dtype=np.uint8)
    crop, box = crop_box(frame, [-5, -10, 100, 50])
    assert box == [0, 0, 60, 30]
    assert crop.shape == frame.shape
    invalid = tmp_path / "bad.jpg"
    invalid.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Không đọc được ảnh"):
        load_image(invalid)


def test_display_rectangle_excludes_ocr_padding_when_outline_missing():
    frame = np.full((100, 140, 3), 80, np.uint8)
    geometry = plate_geometry(frame, [20, 25, 110, 75])
    _, padded = crop_box(frame, [20, 25, 110, 75])
    assert geometry["bbox"] == [20, 25, 110, 75]
    assert geometry["polygon"] is None
    assert geometry["bbox"][0] > padded[0]
    assert geometry["bbox"][3] < padded[3]


def test_tilted_plate_outline_follows_four_edges():
    frame = np.full((140, 240, 3), 80, np.uint8)
    expected = np.array([[40, 44], [205, 64], [198, 99], [33, 78]], dtype=np.int32)
    cv2.fillConvexPoly(frame, expected, (245, 245, 245))
    geometry = plate_geometry(frame, [30, 40, 210, 105])
    assert geometry["polygon"] is not None
    actual = np.array(geometry["polygon"])
    for corner in expected:
        assert np.linalg.norm(actual - corner, axis=1).min() <= 5


def test_character_rectangles_are_not_used_as_plate_outline():
    frame = np.full((100, 200, 3), 240, np.uint8)
    for x in range(35, 165, 20):
        cv2.rectangle(frame, (x, 35), (x + 10, 65), (0, 0, 0), 2)
    assert plate_geometry(frame, [20, 20, 180, 80])["polygon"] is None


@pytest.fixture
def client():
    with TestClient(app) as connection:
        yield connection


def wait_for_job(client, job_id):
    for _ in range(200):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(.02)
    pytest.fail("Job did not finish")


def test_frontend_and_health_available(client):
    assert client.get("/").status_code == 200
    assert "Nhận diện biển số" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
    assert client.get("/assets/favicon.svg").status_code == 200
    health = client.get("/api/health").json()
    assert health["max_upload_bytes"] > 0
    assert "classifier_verified" in health
    assert "classifier_warning" not in health


def test_rejects_wrong_kind_empty_file_missing_jobs(client):
    assert client.post("/api/jobs", data={"kind": "video"}, files={"file": ("x.jpg", b"123")}).status_code == 415
    assert client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.pt", b"123")}).status_code == 415
    assert client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.jpg", b"")}).status_code == 400
    assert client.get("/api/jobs/nonexistent").status_code == 404
    assert client.delete("/api/jobs/nonexistent").status_code == 404


def test_invalid_content_fails_without_real_model_loading(client):
    class ValidationEngine:
        def process_image(self, source, folder, update, cancel):
            load_image(source)
    app.state.store.engine = ValidationEngine()
    response = client.post("/api/jobs", data={"kind": "image"}, files={"file": ("fake.jpg", b"invalid")})
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["id"])
    assert job["status"] == "failed"
    assert "Không đọc được ảnh" in job["error"]


def test_unexpected_crash_masks_internal_details_and_cleans_folder(client):
    from backend.src.config import settings

    class CrashingEngine:
        def process_image(self, source, folder, update, cancel):
            (folder / "partial.jpg").write_bytes(b"leak")
            raise RuntimeError("/secret/internal/path")
    app.state.store.engine = CrashingEngine()
    response = client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.jpg", b"123")})
    job_id = response.json()["id"]
    job = wait_for_job(client, job_id)
    assert job["status"] == "failed"
    assert "/secret/internal/path" not in job["error"]
    assert not (settings.runtime_dir / job_id).exists()
    for index in range(35):
        app.state.store.jobs[f"old-{index}"] = {"id": f"old-{index}", "status": "completed", "created_at": index}
    app.state.store.cleanup()
    assert sum(entry["status"] == "completed" for entry in app.state.store.jobs.values()) <= 30


def test_job_result_and_cancellation(client):
    from backend.src.errors import ProcessingCancelled

    class TestEngine:
        def process_image(self, source, folder, update, cancel):
            for step in range(100):
                if cancel.is_set():
                    raise ProcessingCancelled()
                time.sleep(.005)
                update(step, "Đang kiểm thử")
            return {"kind": "image", "plates": []}
    app.state.store.engine = TestEngine()
    payload = BytesIO()
    Image.new("RGB", (40, 40)).save(payload, format="PNG")
    response = client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.png", payload.getvalue())})
    job_id = response.json()["id"]
    assert client.delete(f"/api/jobs/{job_id}").status_code == 200
    assert wait_for_job(client, job_id)["status"] == "cancelled"
    response = client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.png", payload.getvalue())})
    job = wait_for_job(client, response.json()["id"])
    assert job["status"] == "completed"
    assert job["result"]["plates"] == []


def test_backend_contains_only_inference_modules_and_weight_files():
    from pathlib import Path
    from backend.src.config import ROOT, settings

    allowed_modules = {
        "__init__.py",
        "classifier.py",
        "config.py",
        "errors.py",
        "main.py",
        "model_config.json",
        "pipeline.py",
        "plate_assembly.py",
        "prediction_log.py",
        "preprocessing.py",
    }
    actual_files = {p.name for p in (ROOT / "backend" / "src").iterdir() if p.is_file()}
    assert actual_files == allowed_modules
    assert not (ROOT / "backend" / "weights").exists()
    assert len(settings.weight_files) == 3
    assert (ROOT / "training" / "scripts").is_dir()
