"""Image loading, cropping and rendering shared by image/video inference."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def load_image(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Ảnh quá lớn. Vui lòng dùng ảnh dưới 40 megapixel.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((2400, 2400))
            return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy chọn tệp JPG, PNG, WEBP hoặc BMP hợp lệ.") from exc


def crop_box(frame: np.ndarray, box, padding: float = .03):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    px, py = (x2 - x1) * padding, (y2 - y1) * padding
    coordinates = [max(0, int(x1 - px)), max(0, int(y1 - py)),
                   min(width, int(x2 + px)), min(height, int(y2 + py))]
    a, b, c, d = coordinates
    return frame[b:d, a:c].copy(), coordinates


def _character_outline(characters, crop_origin, raw_box):
    """Fit a display-only rotated rectangle when enough glyphs support its extent."""
    if not characters or len(characters) < 4:
        return None
    from .plate_assembly import sort_characters
    heights = [c["bbox"][3] - c["bbox"][1] for c in characters]
    widths = [c["bbox"][2] - c["bbox"][0] for c in characters]
    height = float(np.median(heights))
    slopes = []
    for row in sort_characters(characters):
        centers = [((c["bbox"][0] + c["bbox"][2]) / 2,
                    (c["bbox"][1] + c["bbox"][3]) / 2) for c in row]
        slopes.extend((by - ay) / (bx - ax) for ax, ay in centers for bx, by in centers
                      if bx - ax > height * .5)
    slope = float(np.median(slopes)) if slopes else 0
    if abs(slope) > .7:
        return None
    angle = np.arctan(slope)
    along = np.array([np.cos(angle), np.sin(angle)])
    across = np.array([-np.sin(angle), np.cos(angle)])
    corners = []
    for character in characters:
        left, top, right, bottom = character["bbox"]
        corners.extend([(left, top), (right, top), (right, bottom), (left, bottom)])
    corners = np.array(corners, dtype=float) + np.array(crop_origin)
    minimum, maximum = corners.min(axis=0), corners.max(axis=0)
    x1, y1, x2, y2 = raw_box
    if maximum[0] - minimum[0] < .55 * (x2 - x1) or maximum[1] - minimum[1] < .2 * (y2 - y1):
        return None
    u, v = corners @ along, corners @ across
    margin_u, margin_v = max(2., float(np.median(widths)) * .15), max(2., height * .08)
    a, b, c, d = u.min() - margin_u, v.min() - margin_v, u.max() + margin_u, v.max() + margin_v
    points = np.array([uu * along + vv * across for uu, vv in [(a, b), (c, b), (c, d), (a, d)]])
    # Reject a fit that escapes the established detector crop or is implausibly small.
    crop_width, crop_height = x2 - x1, y2 - y1
    if (np.any(points.min(axis=0) < np.array([x1, y1]) - np.array([crop_width, crop_height]) * .03 - 1) or
            np.any(points.max(axis=0) > np.array([x2, y2]) + np.array([crop_width, crop_height]) * .03 + 1)):
        return None
    if abs(cv2.contourArea(points.astype(np.float32))) < .2 * crop_width * crop_height:
        return None
    return np.rint(points).astype(int)


def plate_geometry(frame: np.ndarray, box, characters=None) -> dict:
    """Display the unpadded detection, optionally refined to a supported quadrilateral.

    This geometry is for drawing only. OCR keeps its existing padded crop.
    If no contour is supported, enough character boxes can supply a display-only
    orientation/extent estimate. Otherwise retain the detector rectangle.
    """
    _, raw_box = crop_box(frame, box, padding=0)
    roi, roi_box = crop_box(frame, box, padding=.03)
    fallback = {"bbox": raw_box, "polygon": None, "detection_bbox": raw_box, "geometry_source": "detector"}
    fitted = _character_outline(characters, roi_box[:2], raw_box)
    if fitted is not None:
        fitted[:, 0] = np.clip(fitted[:, 0], 0, frame.shape[1])
        fitted[:, 1] = np.clip(fitted[:, 1], 0, frame.shape[0])
        minimum, maximum = fitted.min(axis=0), fitted.max(axis=0)
        fallback = {"bbox": [*minimum.tolist(), *maximum.tolist()], "polygon": fitted.tolist(),
                    "detection_bbox": raw_box, "geometry_source": "characters"}
    if not roi.size or min(roi.shape[:2]) < 12:
        return fallback
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    x1, y1, x2, y2 = raw_box
    detector_area = max(1, (x2 - x1) * (y2 - y1))
    best, best_score = None, -1
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, .012 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = quad.reshape(4, 2).astype(np.float32)
        # A crop boundary or small rectangle inside a character is not a plate outline.
        if np.any(points.min(axis=0) < 1) or np.any(points.max(axis=0) >= np.array([roi.shape[1] - 1, roi.shape[0] - 1])):
            continue
        area = abs(cv2.contourArea(points))
        if not .45 * detector_area <= area <= 1.12 * detector_area:
            continue
        points += np.array(roi_box[:2], dtype=np.float32)
        if characters and any(cv2.pointPolygonTest(points, (
                (char["bbox"][0] + char["bbox"][2]) / 2 + roi_box[0],
                (char["bbox"][1] + char["bbox"][3]) / 2 + roi_box[1]), False) < 0
                for char in characters):
            continue
        minimum, maximum = points.min(axis=0), points.max(axis=0)
        intersection = max(0, min(x2, maximum[0]) - max(x1, minimum[0])) * max(0, min(y2, maximum[1]) - max(y1, minimum[1]))
        candidate_area = float(np.prod(maximum - minimum))
        iou = intersection / max(1, detector_area + candidate_area - intersection)
        if iou < .65:
            continue
        center_delta = abs(points.mean(axis=0) - np.array([(x1 + x2) / 2, (y1 + y2) / 2]))
        if np.any(center_delta > np.array([x2 - x1, y2 - y1]) * .15):
            continue
        sides = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 5:
            continue
        cosines = abs(np.sum(sides * np.roll(sides, -1, axis=0), axis=1) / (lengths * np.roll(lengths, -1)))
        if cosines.max() > .65:
            continue
        score = area / detector_area + iou
        if score > best_score:
            best, best_score = points, score
    if best is None:
        return fallback
    # Consistent clockwise order beginning at the top-left corner.
    center = best.mean(axis=0)
    best = best[np.argsort(np.arctan2(best[:, 1] - center[1], best[:, 0] - center[0]))]
    best = np.roll(best, -int(np.argmin(best.sum(axis=1))), axis=0).astype(int)
    minimum, maximum = best.min(axis=0), best.max(axis=0)
    return {"bbox": [*minimum.tolist(), *maximum.tolist()],
            "polygon": best.tolist(), "detection_bbox": raw_box, "geometry_source": "contour"}


def enhance_plate(plate: np.ndarray) -> np.ndarray:
    """Denoise while preserving edges; compress local lighting contrast.

    Clipped white pixels contain no recoverable detail. This improves local
    contrast but deliberately does not invent missing characters in glare.
    """
    smooth = cv2.bilateralFilter(plate, 5, 35, 35)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def write_image(path: Path, image: np.ndarray):
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not success:
        raise ValueError("Không lưu được ảnh kết quả.")
    path.write_bytes(encoded.tobytes())


def annotate(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    output = frame.copy()
    scale = max(.5, min(1.2, output.shape[1] / 1400))
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        color = (240, 104, 30)
        if detection.get("polygon"):
            cv2.polylines(output, [np.array(detection["polygon"], dtype=np.int32)], True, color, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f'{detection["id"]}. {detection["text"] or "?"} ({detection["confidence"] * 100:.1f}%)'
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        top = max(0, y1 - th - baseline - 10)
        cv2.rectangle(output, (x1, top), (min(output.shape[1], x1 + tw + 10), top + th + baseline + 10), color, -1)
        cv2.putText(output, label, (x1 + 5, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return output
