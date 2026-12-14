"""Prediction log schema, row ordering, video aggregation, and API artifacts."""
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from backend.src.main import app
from backend.src.prediction_log import build_prediction_log


def plate(lines):
    return {"text": " ".join(lines), "lines": lines, "confidence": .94,
            "bbox": [312, 188, 586, 262],
            "characters": [{"label": label, "confidence": .98}
                           for label in "".join(lines)]}


@pytest.mark.parametrize("lines, plate_type, rows", [
    (["51A", "12345"], "two_line", [0, 0, 0, 1, 1, 1, 1, 1]),
    (["51A12345"], "single_line", [0] * 8),
    ([], "unknown", []),
])
def test_plate_log_preserves_recognition_values(lines, plate_type, rows):
    original = plate(lines)
    result = build_prediction_log({"kind": "image", "plates": [original]}, 128.456, "resnet50")
    assert result["status"] == "success"
    assert result["processing_time_ms"] == {"total": 128.46}
    assert result["backbone"] == "resnet50"
    logged = result["plates"][0]
    assert logged["plate_text"] == " ".join(lines)
    assert logged["plate_confidence"] == .94
    assert logged["plate_type"] == plate_type
    assert logged["plate_bbox"] == {"x1": 312, "y1": 188, "x2": 586, "y2": 262}
    assert [char["index"] for char in logged["characters"]] == list(range(len(rows)))
    assert [char["row"] for char in logged["characters"]] == rows
    assert all(char["confidence"] == .98 for char in logged["characters"])
    assert original == plate(lines)


def test_video_log_preserves_best_observation_and_intervals():
    detection = {**plate(["51A12345"]), "intervals": [{"start": 1, "end": 2}], "observations": 6}
    log = build_prediction_log({"kind": "video", "plates": [detection]}, 200, "resnet50")
    assert log["plates"][0]["intervals"] == detection["intervals"]
    assert log["plates"][0]["observations"] == 6


@pytest.mark.parametrize("plates", [[], [plate(["51A", "12345"]), plate(["36A38587"])]])
def test_completed_job_exposes_download_and_server_log(plates, caplog):
    class TestEngine:
        def process_image(self, source, folder, update, cancel):
            return {"kind": "image", "plates": plates}

    with TestClient(app) as client, caplog.at_level(logging.INFO, logger="uvicorn.error.predictions"):
        app.state.store.engine = TestEngine()
        response = client.post("/api/jobs", data={"kind": "image"}, files={"file": ("x.jpg", b"test")})
        job_id = response.json()["id"]
        for _ in range(200):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(.01)
        assert job["status"] == "completed"
        result = job["result"]
        log = result["prediction_log"]
        assert log["processing_time_ms"]["total"] >= 0
        assert len(log["plates"]) == len(plates)
        assert log["status"] == ("success" if plates else "no_plate_detected")
        if not plates:
            assert log["message"] == "No license plate detected."
        download = client.get(result["prediction_log_url"])
        assert download.status_code == 200
        assert download.json() == log
        records = [record for record in caplog.records if record.name == "uvicorn.error.predictions"]
        assert len(records) == 1
        prefix = f"Prediction job {job_id}: "
        assert records[0].getMessage().startswith(prefix)
        assert json.loads(records[0].getMessage()[len(prefix):]) == log
