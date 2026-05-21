"""Classical motion detection and tracking.

This module intentionally avoids ML models. It uses frame differencing to
produce motion boxes, then assigns stable IDs with a small constant-velocity
Kalman tracker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np


Box = tuple[float, float, float, float]


@dataclass
class FrameDifferencingConfig:
    resize_width: Optional[int] = 960
    blur_kernel: int = 5
    threshold: int = 25
    history_alpha: float = 0.02
    use_previous_frame: bool = True
    morph_kernel: int = 5
    dilate_iterations: int = 2
    min_area: float = 500.0
    max_area_ratio: float = 0.35
    min_width: int = 12
    min_height: int = 12
    max_aspect_ratio: float = 8.0
    max_detections: int = 100
    merge_distance: int = 12


class FrameDifferencingDetector:
    """Detect moving blobs with a reference frame or running background.

    Output dictionaries follow the same basic shape as the detector backends:
    bbox_xyxy, cx, cy, conf, class_id, det_class.
    """

    def __init__(
        self,
        config: Optional[FrameDifferencingConfig] = None,
        reference_frame_bgr: Optional[np.ndarray] = None,
    ):
        self.config = config or FrameDifferencingConfig()
        self._reference_gray: Optional[np.ndarray] = None
        self._background: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self.last_mask: Optional[np.ndarray] = None
        if reference_frame_bgr is not None:
            self.set_reference_frame(reference_frame_bgr)

    def reset(self):
        if self._reference_gray is None:
            self._background = None
        else:
            self._background = self._reference_gray.astype("float32")
        self._prev_gray = None
        self.last_mask = None

    def set_reference_frame(self, frame_bgr: np.ndarray):
        """Use a fixed background/reference image for frame differencing."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("reference frame is empty")
        gray, _ = self._prepare_gray(frame_bgr)
        self._reference_gray = gray
        self._background = gray.astype("float32")
        self._prev_gray = None
        self.last_mask = np.zeros_like(gray)

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        gray, scale = self._prepare_gray(frame_bgr)
        if self._background is None:
            self._background = gray.astype("float32")
            self._prev_gray = gray
            self.last_mask = np.zeros_like(gray)
            return []

        bg_uint8 = cv2.convertScaleAbs(self._background)
        if bg_uint8.shape != gray.shape:
            bg_uint8 = cv2.resize(bg_uint8, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        diff = cv2.absdiff(gray, bg_uint8)
        if self.config.use_previous_frame and self._prev_gray is not None:
            diff = cv2.max(diff, cv2.absdiff(gray, self._prev_gray))

        mask = self._motion_mask(diff)
        self.last_mask = mask
        boxes = self._extract_boxes(mask, diff)

        if self._reference_gray is None:
            cv2.accumulateWeighted(gray, self._background, self.config.history_alpha)
        self._prev_gray = gray

        return self._boxes_to_detections(boxes, frame_bgr.shape, scale)

    def _prepare_gray(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        height, width = frame_bgr.shape[:2]
        scale = 1.0
        proc = frame_bgr
        if self.config.resize_width and width > self.config.resize_width:
            scale = self.config.resize_width / float(width)
            proc = cv2.resize(
                frame_bgr,
                (self.config.resize_width, int(round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        kernel = _odd_kernel(self.config.blur_kernel)
        if kernel > 1:
            gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)
        return gray, scale

    def _motion_mask(self, diff: np.ndarray) -> np.ndarray:
        if self.config.threshold <= 0:
            _, mask = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(diff, self.config.threshold, 255, cv2.THRESH_BINARY)

        kernel_size = _odd_kernel(self.config.morph_kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        if self.config.dilate_iterations > 0:
            mask = cv2.dilate(mask, kernel, iterations=self.config.dilate_iterations)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return mask

    def _extract_boxes(self, mask: np.ndarray, diff: np.ndarray) -> list[tuple[Box, float, float]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(mask.shape[0] * mask.shape[1])
        candidates: list[tuple[Box, float, float]] = []

        for contour in contours:
            contour_area = float(cv2.contourArea(contour))
            if contour_area < self.config.min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < self.config.min_width or h < self.config.min_height:
                continue

            bbox_area = float(w * h)
            if bbox_area > frame_area * self.config.max_area_ratio:
                continue

            aspect = max(w / max(1.0, h), h / max(1.0, w))
            if aspect > self.config.max_aspect_ratio:
                continue

            roi_mask = mask[y : y + h, x : x + w]
            roi_diff = diff[y : y + h, x : x + w]
            mean_motion = float(cv2.mean(roi_diff, mask=roi_mask)[0]) / 255.0
            fill_ratio = min(1.0, contour_area / max(1.0, bbox_area))
            conf = max(0.05, min(1.0, 0.15 + 0.55 * mean_motion + 0.30 * fill_ratio))
            candidates.append(((float(x), float(y), float(x + w), float(y + h)), conf, contour_area))

        merged = _merge_boxes(candidates, float(self.config.merge_distance))
        merged.sort(key=lambda item: item[2], reverse=True)
        return merged[: max(1, self.config.max_detections)]

    @staticmethod
    def _boxes_to_detections(
        boxes: Iterable[tuple[Box, float, float]],
        frame_shape: tuple[int, int, int],
        scale: float,
    ) -> list[dict]:
        frame_h, frame_w = frame_shape[:2]
        inv_scale = 1.0 / max(scale, 1e-9)
        detections = []
        for (x1, y1, x2, y2), conf, area in boxes:
            ox1 = _clamp(x1 * inv_scale, 0.0, float(frame_w - 1))
            oy1 = _clamp(y1 * inv_scale, 0.0, float(frame_h - 1))
            ox2 = _clamp(x2 * inv_scale, 0.0, float(frame_w - 1))
            oy2 = _clamp(y2 * inv_scale, 0.0, float(frame_h - 1))
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            cx = 0.5 * (ox1 + ox2)
            cy = 0.5 * (oy1 + oy2)
            detections.append(
                {
                    "bbox_xyxy": (ox1, oy1, ox2, oy2),
                    "cx": cx,
                    "cy": cy,
                    "conf": float(conf),
                    "class_id": -1,
                    "det_class": "motion",
                    "source": "frame_diff",
                    "motion_area": float(area * inv_scale * inv_scale),
                }
            )
        return detections


@dataclass
class KalmanTrackerConfig:
    max_missed: int = 15
    min_hits: int = 2
    iou_threshold: float = 0.03
    distance_threshold: float = 100.0
    distance_scale: float = 1.5
    process_noise: float = 25.0
    measurement_noise: float = 20.0
    size_smoothing: float = 0.75
    emit_predictions: bool = True


class KalmanBoxTracker:
    """Lightweight greedy-assignment tracker with per-track Kalman filters."""

    def __init__(self, config: Optional[KalmanTrackerConfig] = None):
        self.config = config or KalmanTrackerConfig()
        self._next_id = 1
        self._tracks: dict[int, _KalmanTrack] = {}

    def reset(self):
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: Iterable[dict],
        dt: float = 1.0,
        frame_shape: Optional[tuple[int, int] | tuple[int, int, int]] = None,
    ) -> list[dict]:
        detections = list(detections or [])
        dt = max(float(dt), 1e-3)

        for track in self._tracks.values():
            track.predict(dt)

        matches, unmatched_tracks, unmatched_detections = self._match(detections)

        for track_id, det_idx in matches:
            self._tracks[track_id].update(detections[det_idx])

        for track_id in unmatched_tracks:
            self._tracks[track_id].mark_missed()

        for det_idx in unmatched_detections:
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _KalmanTrack(track_id, detections[det_idx], self.config)

        for track_id in list(self._tracks.keys()):
            if self._tracks[track_id].missed > self.config.max_missed:
                self._tracks.pop(track_id, None)

        outputs = []
        for track_id in sorted(self._tracks.keys()):
            track = self._tracks[track_id]
            if track.hits < self.config.min_hits:
                continue
            if track.missed == 0 or self.config.emit_predictions:
                outputs.append(track.to_detection(frame_shape))
        return outputs

    def active_count(self) -> int:
        return len(self._tracks)

    def _match(self, detections: list[dict]) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        track_ids = list(self._tracks.keys())
        if not track_ids:
            return [], set(), set(range(len(detections)))
        if not detections:
            return [], set(track_ids), set()

        candidates = []
        for track_id in track_ids:
            track = self._tracks[track_id]
            pred_box = track.predicted_bbox()
            pred_cx, pred_cy = track.center()
            gate = max(
                self.config.distance_threshold,
                math.sqrt(max(1.0, track.width * track.height)) * self.config.distance_scale,
            )

            for det_idx, detection in enumerate(detections):
                if detection.get("det_class") != track.det_class:
                    continue
                det_box = detection["bbox_xyxy"]
                overlap = iou(pred_box, det_box)
                dist = math.hypot(float(detection["cx"]) - pred_cx, float(detection["cy"]) - pred_cy)
                if overlap < self.config.iou_threshold and dist > gate:
                    continue
                cost = (1.0 - overlap) + (dist / max(gate, 1e-6))
                candidates.append((cost, track_id, det_idx))

        candidates.sort(key=lambda item: item[0])
        used_tracks = set()
        used_detections = set()
        matches = []
        for _, track_id, det_idx in candidates:
            if track_id in used_tracks or det_idx in used_detections:
                continue
            used_tracks.add(track_id)
            used_detections.add(det_idx)
            matches.append((track_id, det_idx))

        return (
            matches,
            set(track_ids) - used_tracks,
            set(range(len(detections))) - used_detections,
        )


class _KalmanTrack:
    def __init__(self, track_id: int, detection: dict, config: KalmanTrackerConfig):
        self.track_id = int(track_id)
        self.config = config
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        cx = float(detection["cx"])
        cy = float(detection["cy"])

        self.state = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float64)
        self.covariance = np.eye(4, dtype=np.float64) * 100.0
        self.width = max(1.0, float(x2 - x1))
        self.height = max(1.0, float(y2 - y1))
        self.det_class = detection.get("det_class", "motion")
        self.conf = float(detection.get("conf", 1.0))
        self.hits = 1
        self.age = 1
        self.missed = 0

    def predict(self, dt: float):
        transition = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = self.config.process_noise
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        process = q * np.array(
            [
                [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
                [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
                [dt3 / 2.0, 0.0, dt2, 0.0],
                [0.0, dt3 / 2.0, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process
        self.age += 1

    def update(self, detection: dict):
        z = np.array([[float(detection["cx"])], [float(detection["cy"])]], dtype=np.float64)
        measurement = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        noise = np.eye(2, dtype=np.float64) * self.config.measurement_noise
        residual = z - measurement @ self.state
        innovation = measurement @ self.covariance @ measurement.T + noise
        gain = self.covariance @ measurement.T @ np.linalg.inv(innovation)
        self.state = self.state + gain @ residual
        self.covariance = (np.eye(4, dtype=np.float64) - gain @ measurement) @ self.covariance

        x1, y1, x2, y2 = detection["bbox_xyxy"]
        observed_w = max(1.0, float(x2 - x1))
        observed_h = max(1.0, float(y2 - y1))
        keep = _clamp(self.config.size_smoothing, 0.0, 0.98)
        self.width = keep * self.width + (1.0 - keep) * observed_w
        self.height = keep * self.height + (1.0 - keep) * observed_h
        self.det_class = detection.get("det_class", self.det_class)
        self.conf = float(detection.get("conf", self.conf))
        self.hits += 1
        self.missed = 0

    def mark_missed(self):
        self.missed += 1

    def center(self) -> tuple[float, float]:
        return float(self.state[0, 0]), float(self.state[1, 0])

    def predicted_bbox(self) -> Box:
        cx, cy = self.center()
        half_w = 0.5 * self.width
        half_h = 0.5 * self.height
        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def to_detection(self, frame_shape=None) -> dict:
        x1, y1, x2, y2 = self.predicted_bbox()
        if frame_shape is not None:
            frame_h, frame_w = frame_shape[:2]
            x1 = _clamp(x1, 0.0, float(frame_w - 1))
            y1 = _clamp(y1, 0.0, float(frame_h - 1))
            x2 = _clamp(x2, 0.0, float(frame_w - 1))
            y2 = _clamp(y2, 0.0, float(frame_h - 1))

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        predicted = self.missed > 0
        conf = self.conf * (0.80 ** self.missed if predicted else 1.0)
        vx = float(self.state[2, 0])
        vy = float(self.state[3, 0])
        return {
            "id": self.track_id,
            "bbox_xyxy": (x1, y1, x2, y2),
            "cx": cx,
            "cy": cy,
            "conf": float(max(0.0, min(1.0, conf))),
            "class_id": -1,
            "det_class": self.det_class,
            "source": "kalman_frame_diff",
            "predicted": predicted,
            "missed": self.missed,
            "hits": self.hits,
            "age": self.age,
            "vx": vx,
            "vy": vy,
        }


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def _merge_boxes(
    boxes: list[tuple[Box, float, float]],
    merge_distance: float,
) -> list[tuple[Box, float, float]]:
    if merge_distance <= 0 or len(boxes) <= 1:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        next_boxes: list[tuple[Box, float, float]] = []
        used = [False] * len(merged)
        for idx, current in enumerate(merged):
            if used[idx]:
                continue
            cur_box, cur_conf, cur_area = current
            used[idx] = True
            for other_idx in range(idx + 1, len(merged)):
                if used[other_idx]:
                    continue
                other_box, other_conf, other_area = merged[other_idx]
                if _boxes_touch_or_near(cur_box, other_box, merge_distance):
                    cur_box = _union_box(cur_box, other_box)
                    cur_conf = max(cur_conf, other_conf)
                    cur_area += other_area
                    used[other_idx] = True
                    changed = True
            next_boxes.append((cur_box, cur_conf, cur_area))
        merged = next_boxes
    return merged


def _boxes_touch_or_near(a: Box, b: Box, pad: float) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (
        ax2 + pad < bx1
        or bx2 + pad < ax1
        or ay2 + pad < by1
        or by2 + pad < ay1
    )


def _union_box(a: Box, b: Box) -> Box:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return (min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2))


def _odd_kernel(value: int) -> int:
    value = max(1, int(value))
    if value % 2 == 0:
        value += 1
    return value


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
