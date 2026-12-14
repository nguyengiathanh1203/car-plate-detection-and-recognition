"""Order character boxes geometrically, preserving one or two text rows."""
from statistics import median
import re


def sort_characters(characters: list[dict]) -> list[list[dict]]:
    if not characters:
        return []
    height = median(max(1, c["bbox"][3] - c["bbox"][1]) for c in characters)
    # Estimate a mild baseline tilt from nearby characters on the same row.
    centers = [((c["bbox"][0] + c["bbox"][2]) / 2,
                (c["bbox"][1] + c["bbox"][3]) / 2, c) for c in characters]
    slopes = [(yb - ya) / (xb - xa) for xa, ya, _ in centers for xb, yb, _ in centers
              if xb - xa > height and abs(yb - ya) < height * .45]
    slope = median(slopes) if slopes else 0
    ordered = sorted(centers, key=lambda item: item[1] - slope * item[0])
    levels = [y - slope * x for x, y, _ in ordered]
    gaps = [levels[i + 1] - levels[i] for i in range(len(levels) - 1)]
    split = max(range(len(gaps)), key=gaps.__getitem__) + 1 if gaps else 0
    if split and gaps[split - 1] > height * .55:
        rows = [ordered[:split], ordered[split:]]
    else:
        rows = [ordered]
    return [[item[2] for item in sorted(row, key=lambda item: item[0])] for row in rows]


def assemble_plate(characters: list[dict]) -> dict:
    rows = sort_characters(characters)
    lines = ["".join(c["label"] for c in row) for row in rows]
    return {"text": " ".join(lines), "lines": lines,
            "characters": [c for row in rows for c in row]}


def plate_key(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class VideoPlateIndex:
    """Group exact recognized strings, preserving separated appearance intervals."""

    def __init__(self, sample_seconds: float):
        self.sample_seconds = sample_seconds
        self.records: list[dict] = []
        self._by_text: dict[str, dict] = {}

    def add(self, detection: dict, timestamp: float) -> tuple[dict, bool]:
        key = plate_key(detection["text"])
        # Do not collapse unreadable regions or short fragments into a single plate.
        record = self._by_text.get(key) if len(key) >= 5 else None
        if record is None:
            record = {**detection, "id": len(self.records) + 1, "intervals": [], "observations": 0}
            self.records.append(record)
            if len(key) >= 5:
                self._by_text[key] = record
        intervals = record["intervals"]
        if intervals and timestamp - intervals[-1]["end"] <= self.sample_seconds * 2.1:
            intervals[-1]["end"] = round(timestamp, 3)
        else:
            intervals.append({"start": round(timestamp, 3), "end": round(timestamp, 3)})
        record["observations"] += 1
        better = detection["confidence"] > record["confidence"] or record["observations"] == 1
        if better:
            for field in ("text", "lines", "characters", "confidence", "bbox", "crop_url", "polygon",
                          "crop_bbox", "detection_bbox", "geometry_source", "detection_confidence", "recognition_confidence"):
                if field in detection:
                    record[field] = detection[field]
        return record, better
