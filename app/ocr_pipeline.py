import logging
import math
import re
import time
from typing import Dict, List, Sequence, Tuple

import cv2
import easyocr
import numpy as np
from PIL import Image, ImageOps


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger("ocr_pipeline")
OCR_CHARACTERS = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя-–—~/"
)
NUMERIC_CHARACTERS = "0123456789-"


def _rotate_bound(image: np.ndarray, angle: float) -> Tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = int(height * sine + width * cosine)
    new_height = int(height * cosine + width * sine)
    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]
    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, matrix


def _estimate_skew(detections: Sequence) -> float:
    angles = []
    for detection in detections:
        if len(detection) < 3 or len(str(detection[1]).strip()) < 2:
            continue
        points = np.asarray(detection[0], dtype=np.float32)
        edges = [
            points[(index + 1) % 4] - points[index]
            for index in range(4)
        ]
        edge = max(edges, key=lambda value: float(np.linalg.norm(value)))
        angle = math.degrees(math.atan2(float(edge[1]), float(edge[0])))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        if 8 <= abs(angle) <= 75:
            angles.append(angle)
    return float(np.median(angles)) if angles else 0.0


def _enhance_for_ocr(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.fastNlMeansDenoising(
        gray,
        None,
        h=4,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


def _perspective_crop(image: np.ndarray, box: Sequence) -> np.ndarray:
    points = np.asarray(box, dtype=np.float32)
    if points.shape != (4, 2):
        return np.empty((0, 0, 3), dtype=np.uint8)

    width = int(max(
        np.linalg.norm(points[1] - points[0]),
        np.linalg.norm(points[2] - points[3]),
    ))
    height = int(max(
        np.linalg.norm(points[2] - points[1]),
        np.linalg.norm(points[3] - points[0]),
    ))
    if width < 2 or height < 2:
        return np.empty((0, 0, 3), dtype=np.uint8)

    destination = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    crop = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(points, destination),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if crop.shape[1] < crop.shape[0]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    scale = min(3.0, max(1.0, 96.0 / max(1, crop.shape[0])))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(crop, 6, 6, 8, 8, cv2.BORDER_REPLICATE)


def _box_profile(box: Sequence) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    points = np.asarray(box, dtype=np.float32)
    edges = [
        points[(index + 1) % 4] - points[index]
        for index in range(4)
    ]
    lengths = [float(np.linalg.norm(edge)) for edge in edges]
    long_index = int(np.argmax(lengths))
    axis = edges[long_index] / max(lengths[long_index], 1.0)
    normal = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    short_side = max(1.0, min(lengths))
    projections = points @ axis
    return points.mean(axis=0), axis, angle, short_side, np.asarray(
        [float(projections.min()), float(projections.max())],
        dtype=np.float32,
    )


def _same_text_line(box_a: Sequence, box_b: Sequence) -> bool:
    points_a = np.asarray(box_a, dtype=np.float32)
    points_b = np.asarray(box_b, dtype=np.float32)
    center_a, axis_a, angle_a, height_a, interval_a = _box_profile(points_a)
    center_b, _, angle_b, height_b, _ = _box_profile(points_b)
    angle_delta = abs((angle_a - angle_b + 90) % 180 - 90)
    if angle_delta > 15:
        return False

    normal = np.asarray([-axis_a[1], axis_a[0]], dtype=np.float32)
    normal_distance = abs(float(np.dot(center_b - center_a, normal)))
    if normal_distance > max(height_a, height_b) * 0.35 + 3:
        return False

    projections_b = points_b @ axis_a
    interval_b = (float(projections_b.min()), float(projections_b.max()))
    overlap = max(
        0.0,
        min(float(interval_a[1]), float(interval_b[1]))
        - max(float(interval_a[0]), float(interval_b[0])),
    )
    shorter = min(
        float(interval_a[1] - interval_a[0]),
        float(interval_b[1] - interval_b[0]),
    )
    return overlap >= max(4.0, shorter * 0.20)


def _transform_detection(detection: Sequence, matrix: np.ndarray) -> Tuple:
    box, text, confidence = detection
    points = np.asarray(box, dtype=np.float32)
    transformed = points @ matrix[:, :2].T + matrix[:, 2]
    return transformed.tolist(), text, confidence


def _looks_like_marking(text: str) -> bool:
    normalized = str(text).upper()
    digits = sum(character.isdigit() for character in normalized)
    return (
        bool(re.search(r"MMK|ММК|TMK|ТМК|SEVERSTAL|СЕВЕРСТАЛЬ", normalized))
        or bool(re.search(r"[2Z][0OQD][0-9OQD]{2}", normalized))
        or bool(re.search(r"[0-9]{2}[ГGF/][0-9]", normalized))
        or bool(re.search(r"[A-Z0-9]{4,6}\s*[-–—/]\s*[A-Z0-9]{3,7}", normalized))
        or digits >= 8
    )


class OCRPipeline:
    def __init__(self, gpu: bool = False, model_version: str = "easyocr-rus-en-1.7.2"):
        self.model_version = model_version
        LOGGER.info("Loading EasyOCR model version=%s gpu=%s", model_version, gpu)
        self.reader = easyocr.Reader(["ru", "en"], gpu=gpu)

    @staticmethod
    def prepare_image(image: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
        started = time.perf_counter()
        image = ImageOps.exif_transpose(image).convert("RGB")
        max_side = max(image.size)
        scale = min(1.0, 2800 / max_side)
        if scale < 1.0:
            image = image.resize(
                (int(image.width * scale), int(image.height * scale)),
                Image.Resampling.LANCZOS,
            )
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        return bgr, {"preprocess_seconds": time.perf_counter() - started}

    def _read(
        self,
        image: np.ndarray,
        allowlist: str = OCR_CHARACTERS,
        text_threshold: float = 0.55,
        low_text: float = 0.30,
        mag_ratio: float = 1.2,
    ) -> List:
        return self.reader.readtext(
            image,
            detail=1,
            paragraph=False,
            allowlist=allowlist,
            canvas_size=3200,
            mag_ratio=mag_ratio,
            text_threshold=text_threshold,
            low_text=low_text,
        )

    @staticmethod
    def _marking_region(detections: Sequence, image: np.ndarray):
        boxes = [
            np.asarray(detection[0], dtype=np.float32)
            for detection, _ in detections
            if len(detection) >= 3 and _looks_like_marking(detection[1])
        ]
        if not boxes:
            return None

        points = np.concatenate(boxes, axis=0)
        height, width = image.shape[:2]
        left = max(0, int(np.floor(points[:, 0].min())) - 16)
        top = max(0, int(np.floor(points[:, 1].min())) - 16)
        right = min(width, int(np.ceil(points[:, 0].max())) + 16)
        bottom = min(height, int(np.ceil(points[:, 1].max())) + 16)
        if right - left < 80 or bottom - top < 60:
            return None

        scale = 2.0
        crop = image[top:bottom, left:right]
        enlarged = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        return enlarged, (left, top), scale

    @staticmethod
    def _map_region_detection(detection: Sequence, origin: Tuple[int, int], scale: float) -> Tuple:
        box, text, confidence = detection
        points = np.asarray(box, dtype=np.float32) / scale
        points += np.asarray(origin, dtype=np.float32)
        return points.tolist(), text, confidence

    @staticmethod
    def _add_variant(line: Dict, text: str, confidence: float, source: str) -> None:
        text = " ".join(str(text).split()).strip()
        if not text:
            return
        existing = next(
            (variant for variant in line["variants"] if variant["text"] == text),
            None,
        )
        if existing:
            if confidence > existing["confidence"]:
                existing["confidence"] = confidence
                existing["source"] = source
        else:
            line["variants"].append({
                "text": text,
                "confidence": confidence,
                "source": source,
            })
        current_length = len(re.sub(r"[^A-ZА-Я0-9]", "", line["text"].upper()))
        candidate_length = len(re.sub(r"[^A-ZА-Я0-9]", "", text.upper()))
        current_score = line["confidence"] + min(current_length, 20) * 0.01
        candidate_score = confidence + min(candidate_length, 20) * 0.01
        if (
            source == "full" and candidate_score > current_score
        ) or (not line["text"] and confidence > line["confidence"]):
            line["text"] = text
            line["raw_text"] = text
            line["confidence"] = confidence

    @classmethod
    def _merge_variants(cls, detections: Sequence, image: np.ndarray) -> List[Dict]:
        merged: List[Dict] = []
        for detection, source in detections:
            if len(detection) < 3:
                continue
            box, text, raw_confidence = detection
            text = " ".join(str(text).split()).strip()
            if not text:
                continue
            confidence = float(raw_confidence)
            match = next(
                (
                    line for line in merged
                    if _same_text_line(line["box"], box)
                ),
                None,
            )
            if match is None:
                points = np.asarray(box, dtype=np.float32)
                line = {
                    "box": points.astype(np.int32).tolist(),
                    "text": "" if source == "numeric" else text,
                    "raw_text": "" if source == "numeric" else text,
                    "confidence": 0.0 if source == "numeric" else confidence,
                    "status": "needs_review",
                    "variants": [],
                }
                cls._add_variant(line, text, confidence, source)
                merged.append(line)
            else:
                cls._add_variant(match, text, confidence, source)
                if source == "full":
                    current_area = cv2.contourArea(np.asarray(match["box"], dtype=np.float32))
                    candidate_area = cv2.contourArea(np.asarray(box, dtype=np.float32))
                    if candidate_area > current_area:
                        match["box"] = np.asarray(box, dtype=np.int32).tolist()

        merged_pair = True
        while merged_pair:
            merged_pair = False
            for first_index, first in enumerate(merged):
                for second_index in range(first_index + 1, len(merged)):
                    second = merged[second_index]
                    if not _same_text_line(first["box"], second["box"]):
                        continue
                    for variant in second["variants"]:
                        cls._add_variant(
                            first,
                            variant["text"],
                            variant["confidence"],
                            variant["source"],
                        )
                    first_area = cv2.contourArea(
                        np.asarray(first["box"], dtype=np.float32)
                    )
                    second_area = cv2.contourArea(
                        np.asarray(second["box"], dtype=np.float32)
                    )
                    if second_area > first_area:
                        first["box"] = second["box"]
                    del merged[second_index]
                    merged_pair = True
                    break
                if merged_pair:
                    break

        merged.sort(key=lambda line: (
            min(point[1] for point in line["box"]),
            min(point[0] for point in line["box"]),
        ))
        for number, line in enumerate(merged, start=1):
            line["number"] = number
            line["crop"] = _perspective_crop(image, line["box"])
        return merged

    def _recognize_crops(self, lines: List[Dict]) -> None:
        for line in lines:
            text = line["text"].upper()
            digit_count = sum(character.isdigit() for character in text)
            if not (
                _looks_like_marking(text)
                or (8 <= digit_count <= 12 and not any(char in text for char in "X*"))
            ):
                continue
            crop = line["crop"]
            if crop.size == 0:
                continue
            recognized = self.reader.recognize(
                crop,
                detail=1,
                allowlist=OCR_CHARACTERS,
                contrast_ths=0.05,
                adjust_contrast=0.7,
            )
            for _, text, confidence in recognized:
                self._add_variant(line, text, float(confidence), "crop")

            if sum(character.isdigit() for character in line["text"]) < 4:
                continue
            numeric = self.reader.recognize(
                crop,
                detail=1,
                allowlist=NUMERIC_CHARACTERS,
                contrast_ths=0.05,
                adjust_contrast=0.7,
            )
            for _, text, confidence in numeric:
                self._add_variant(line, text, float(confidence), "numeric")

    def analyze(self, image: Image.Image, confidence_threshold: float = 0.60) -> Dict:
        started_total = time.perf_counter()
        timings: Dict[str, float] = {}
        original, timing = self.prepare_image(image)
        timings.update(timing)

        started = time.perf_counter()
        initial = self._read(original)
        timings["initial_detection_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        skew_angle = _estimate_skew(initial)
        oriented, rotation_matrix = _rotate_bound(original, skew_angle)
        enhanced = _enhance_for_ocr(oriented)
        timings["orientation_and_enhancement_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        color_detections = self._read(oriented)
        enhanced_detections = self._read(enhanced)
        numeric_detections = [
            _transform_detection(detection, rotation_matrix)
            for detection in self._read(original, allowlist=NUMERIC_CHARACTERS)
        ]
        oriented_numeric_detections = self._read(
            oriented,
            allowlist=NUMERIC_CHARACTERS,
        )
        timings["recognition_seconds"] = time.perf_counter() - started

        detections = (
            [
                (_transform_detection(detection, rotation_matrix), "full")
                for detection in initial
            ]
            + [(detection, "full") for detection in color_detections]
            + [(detection, "full") for detection in enhanced_detections]
            + [(detection, "numeric") for detection in numeric_detections]
            + [(detection, "numeric") for detection in oriented_numeric_detections]
        )
        started = time.perf_counter()
        marking_region = self._marking_region(detections, oriented)
        if marking_region is not None:
            enlarged_region, origin, scale = marking_region
            region_full = self._read(
                enlarged_region,
                text_threshold=0.45,
                low_text=0.25,
                mag_ratio=1.0,
            )
            region_numeric = self._read(
                enlarged_region,
                allowlist=NUMERIC_CHARACTERS,
                text_threshold=0.45,
                low_text=0.25,
                mag_ratio=1.0,
            )
            detections.extend(
                (
                    self._map_region_detection(detection, origin, scale),
                    "full",
                )
                for detection in region_full
            )
            detections.extend(
                (
                    self._map_region_detection(detection, origin, scale),
                    "numeric",
                )
                for detection in region_numeric
            )
        timings["marking_region_seconds"] = time.perf_counter() - started
        lines = self._merge_variants(detections, oriented)

        started = time.perf_counter()
        self._recognize_crops(lines)
        timings["crop_recognition_seconds"] = time.perf_counter() - started

        for line in lines:
            line["status"] = (
                "found" if line["confidence"] >= confidence_threshold else "needs_review"
            )
        flat_candidates = [
            {
                "number": line["number"],
                "text": variant["text"],
                "confidence": variant["confidence"],
                "source": variant["source"],
            }
            for line in lines
            for variant in line["variants"]
        ]
        timings["total_seconds"] = time.perf_counter() - started_total
        return {
            "lines": lines,
            "field_candidates": flat_candidates,
            "status": "completed" if lines else "no_text_detected",
            "oriented_image": oriented,
            "skew_correction_degrees": skew_angle,
            "timings": timings,
            "model_version": self.model_version,
        }
