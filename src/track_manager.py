"""
In-memory track lifecycle manager.

Each camera pipeline owns one TrackManager.
Call update() every frame; finalized tracks are returned by pop_finalized().
"""

import time
import math
from typing import Optional

# minimum detector hits + bbox area before we run secondary classifiers
STABLE_MIN_HITS  = 3
STABLE_MIN_AREA  = 3000.0   # px²
STABLE_MIN_CONF  = 0.45

# seconds without observation before a track is considered gone
TRACK_TIMEOUT_S  = 2.0

# speed classification thresholds (px/s, per-camera; tune per deployment)
_SPEED_THRESHOLDS = {
    "stopped": 5.0,
    "slow":    40.0,
    "normal":  100.0,
    # above 100 → "fast"
}


def speed_class(px_per_s: Optional[float]) -> Optional[str]:
    if px_per_s is None:
        return None
    if px_per_s < _SPEED_THRESHOLDS["stopped"]:
        return "stopped"
    if px_per_s < _SPEED_THRESHOLDS["slow"]:
        return "slow"
    if px_per_s < _SPEED_THRESHOLDS["normal"]:
        return "normal"
    return "fast"


class TrackState:
    def __init__(
        self,
        track_uid,
        camera_id,
        jetson_id,
        local_track_id,
        first_seen_ts,
        last_seen_ts,
        first_seen_t,
        last_seen_mono=0.0,
    ):
        self.track_uid = track_uid
        self.camera_id = camera_id
        self.jetson_id = jetson_id
        self.local_track_id = local_track_id
        self.first_seen_ts = first_seen_ts
        self.last_seen_ts = last_seen_ts
        self.first_seen_t = first_seen_t

        self.n_observations = 0
        self.n_detector_hits = 0
        self.is_stable = False

        # geometry history
        self.bbox_areas = []
        self.centroids = []  # [(cx, cy, mono_t)]
        self.last_bbox = None  # (x1,y1,x2,y2)

        # raw detector confidence list
        self.confs = []
        self.classes = []

        # secondary attribute observations (appended by pipeline)
        self.attr_obs = []

        # line crossing debounce: set of line_id strings already crossed
        self.crossed_lines = set()

        self.last_seen_mono = last_seen_mono
        self.finalized = False

    # -------------------------------------------------------------------
    def update(self, ts: str, bbox_xyxy: tuple, conf: float,
               det_class: str, frame_mono: float):
        x1, y1, x2, y2 = bbox_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        area = (x2 - x1) * (y2 - y1)

        self.last_seen_ts   = ts
        self.last_seen_mono = frame_mono
        self.last_bbox      = bbox_xyxy
        self.n_observations += 1
        self.n_detector_hits += 1
        self.bbox_areas.append(area)
        self.centroids.append((cx, cy, frame_mono))
        self.confs.append(conf)
        self.classes.append(det_class)

        if not self.is_stable and self._check_stable():
            self.is_stable = True

    def _check_stable(self) -> bool:
        if self.n_detector_hits < STABLE_MIN_HITS:
            return False
        if not self.confs or max(self.confs) < STABLE_MIN_CONF:
            return False
        if not self.bbox_areas or max(self.bbox_areas) < STABLE_MIN_AREA:
            return False
        return True

    def current_speed_px_s(self) -> Optional[float]:
        if len(self.centroids) < 2:
            return None
        (cx1, cy1, t1) = self.centroids[-2]
        (cx2, cy2, t2) = self.centroids[-1]
        dt = t2 - t1
        if dt <= 0:
            return None
        dx, dy = cx2 - cx1, cy2 - cy1
        return math.hypot(dx, dy) / dt

    def dominant_class(self) -> Optional[str]:
        if not self.classes:
            return None
        return max(set(self.classes), key=self.classes.count)

    def mean_conf(self) -> float:
        return float(sum(self.confs) / len(self.confs)) if self.confs else 0.0

    def max_bbox_area(self) -> float:
        return max(self.bbox_areas) if self.bbox_areas else 0.0

    def avg_bbox_area(self) -> float:
        return sum(self.bbox_areas) / len(self.bbox_areas) if self.bbox_areas else 0.0

    def duration_s(self) -> float:
        return time.monotonic() - self.first_seen_t


class TrackManager:
    def __init__(self, camera_id: str, jetson_id: str,
                 timeout_s: float = TRACK_TIMEOUT_S):
        self.camera_id  = camera_id
        self.jetson_id  = jetson_id
        self.timeout_s  = timeout_s
        self._tracks = {}
        self._finalized = []
        self._uid_counter = 0

    # ------------------------------------------------------------------
    def update(
        self,
        ts: str,
        frame_mono: float,
        detections,   # list of {id, bbox_xyxy, conf, det_class}
    ):
        """
        Process one frame's detections.
        Returns list of newly-stable tracks (just became stable this frame).
        """
        seen_ids = set()
        newly_stable = []

        for det in detections:
            tid = det["id"]
            seen_ids.add(tid)

            if tid not in self._tracks:
                self._uid_counter += 1
                uid = f"{self.camera_id}__{self._uid_counter:06d}"
                self._tracks[tid] = TrackState(
                    track_uid       = uid,
                    camera_id       = self.camera_id,
                    jetson_id       = self.jetson_id,
                    local_track_id  = tid,
                    first_seen_ts   = ts,
                    last_seen_ts    = ts,
                    first_seen_t    = frame_mono,
                    last_seen_mono  = frame_mono,
                )

            trk = self._tracks[tid]
            was_stable = trk.is_stable
            trk.update(ts, det["bbox_xyxy"], det["conf"], det["det_class"], frame_mono)

            if trk.is_stable and not was_stable:
                newly_stable.append(trk)

        # check for disappeared tracks
        now = time.monotonic()
        to_finalize = [
            tid for tid, trk in self._tracks.items()
            if tid not in seen_ids and (now - trk.last_seen_mono) > self.timeout_s
        ]
        for tid in to_finalize:
            trk = self._tracks.pop(tid)
            trk.finalized = True
            self._finalized.append(trk)

        return newly_stable

    def pop_finalized(self):
        """Return and clear the list of finalized tracks."""
        out, self._finalized = self._finalized, []
        return out

    def finalize_all(self, exit_reason: str = "pipeline_stop"):
        """Flush all in-flight tracks at pipeline shutdown."""
        remaining = list(self._tracks.values())
        self._tracks.clear()
        for trk in remaining:
            trk.finalized = True
            trk.exit_reason = exit_reason  # type: ignore[attr-defined]
        return remaining

    def get(self, local_track_id: int) -> Optional[TrackState]:
        return self._tracks.get(local_track_id)

    def active_count(self) -> int:
        return len(self._tracks)
