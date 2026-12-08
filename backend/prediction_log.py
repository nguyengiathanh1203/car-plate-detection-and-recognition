"""Serialize completed image/video predictions without image buffers or artifact URLs."""


def build_prediction_log(result: dict, elapsed_ms: float, backbone: str) -> dict:
    plates = []
    for plate in result["plates"]:
        characters = []
        offset = 0
        for row, line in enumerate(plate["lines"]):
            for character in plate["characters"][offset:offset + len(line)]:
                characters.append({"index": len(characters), "label": character["label"],
                                   "confidence": character["confidence"], "row": row})
            offset += len(line)
        x1, y1, x2, y2 = plate["bbox"]
        entry = {"plate_text": plate["text"], "plate_confidence": plate["confidence"],
                 "plate_type": ("two_line" if len(plate["lines"]) == 2 else
                                "single_line" if plate["lines"] else "unknown"),
                 "plate_bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                 "characters": characters}
        if result["kind"] == "video":
            entry["intervals"] = plate["intervals"]
            entry["observations"] = plate["observations"]
        plates.append(entry)
    log = {"status": "success" if plates else "no_plate_detected",
           "processing_time_ms": {"total": round(elapsed_ms, 2)},
           "backbone": backbone, "plates": plates}
    if not plates:
        log["message"] = "No license plate detected."
    return log
