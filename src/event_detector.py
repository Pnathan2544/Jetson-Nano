"""
Event detection: line crossing, ROI entry/exit, anomaly candidates.

Annotation JSON format (from annotate.py):
{
  "lines": [{"label":"in","x1":...,"y1":...,"x2":...,"y2":...}, ...],
  "roi":   [{"x":...,"y":...}, ...]         # polygon
}
"""

import json
import numpy as np
from typing import Optional
from pathlib import Path


# anomaly thresholds
STOPPED_THRESHOLD_S  = 12.0   # seconds stopped in ROI → anomaly
STOPPED_SPEED_PX_S   = 5.0    # px/s considered "stopped"


def _sign(v: float) -> int:
    return 1 if v > 0 else (-1 if v < 0 else 0)


def _cross2d(ax, ay, bx, by) -> float:
    return ax * by - ay * bx


def _side(lx1, ly1, lx2, ly2, px, py) -> float:
    """Signed cross product: which side of line (p1→p2) is point p on."""
    return _cross2d(lx2 - lx1, ly2 - ly1, px - lx1, py - ly1)


def point_in_polygon(px: float, py: float, polygon) -> bool:
    """Ray-casting polygon containment."""
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside


class CameraGeometry:
    """Loaded once per camera from the annotation JSON."""

    def __init__(self, annotation_path: str, camera_id: str):
        self.camera_id = camera_id
        self.lines = []        # {label, x1,y1,x2,y2}
        self.roi_polygon = []  # [(x,y), ...]

        if not annotation_path:
            return

        path = Path(annotation_path)
        if not path.exists() or path.is_dir():
            return

        data = json.loads(path.read_text())
        self.lines = data.get("lines", [])
        roi_pts = data.get("roi") or []
        self.roi_polygon = [(p["x"], p["y"]) for p in roi_pts]

    def in_roi(self, cx: float, cy: float) -> bool:
        if not self.roi_polygon:
            return True   # no ROI defined → treat entire frame as active
        return point_in_polygon(cx, cy, self.roi_polygon)

    def roi_id(self) -> str:
        return f"{self.camera_id}_roi" if self.roi_polygon else ""


class EventDetector:
    """
    One per camera. Stateful: tracks previous centroid per track_uid for crossing detection.
    """

    def __init__(self, geometry: CameraGeometry):
        self.geom = geometry
        # {track_uid: (cx, cy, side_per_line_idx)}
        self._prev = {}
        # {track_uid: ts_first_stopped}
        self._stopped_since = {}

    def process(
        self,
        track_uid: str,
        cx: float,
        cy: float,
        frame_mono: float,
        speed_px_s: Optional[float],
        speed_cls: Optional[str],
        crossed_set: set,           # track's already-crossed line IDs (mutated in place)
        ts: str,
    ) -> list:
        """
        Returns a list of event dicts to be written to the DB.
        Each dict is a complete row for the `event` table.
        """
        events = []

        # --- line crossing ---
        if track_uid in self._prev:
            prev_cx, prev_cy, prev_sides = self._prev[track_uid]
            for i, line in enumerate(self.geom.lines):
                line_id = f"{self.geom.camera_id}_L{i}_{line['label']}"
                if line_id in crossed_set:
                    continue  # debounced: only once per track per line

                curr_side = _side(line["x1"], line["y1"], line["x2"], line["y2"], cx, cy)
                prev_side = prev_sides[i]

                if prev_side != 0 and curr_side != 0 and _sign(prev_side) != _sign(curr_side):
                    crossed_set.add(line_id)
                    events.append({
                        "ts":              ts,
                        "camera_id":       self.geom.camera_id,
                        "track_uid":       track_uid,
                        "event_type":      "line_crossing",
                        "event_subtype":   None,
                        "roi_id":          self.geom.roi_id() or None,
                        "direction":       line["label"],      # 'in' or 'out'
                        "speed_class":     speed_cls,
                        "speed_kmh_est":   None,
                        "speed_calibrated": 0,
                        "confidence":      1.0,
                        "payload_json":    json.dumps({"line_id": line_id, "line_idx": i}),
                    })

            # update stored sides
            self._prev[track_uid] = (
                cx, cy,
                [_side(l["x1"], l["y1"], l["x2"], l["y2"], cx, cy)
                 for l in self.geom.lines],
            )
        else:
            # first time we see this track: record sides, no crossing yet
            self._prev[track_uid] = (
                cx, cy,
                [_side(l["x1"], l["y1"], l["x2"], l["y2"], cx, cy)
                 for l in self.geom.lines],
            )

        # --- ROI entry / exit ---
        currently_in = self.geom.in_roi(cx, cy)
        prev_in = self._prev.get(f"__roi_{track_uid}")
        roi_entry_id = f"__roi_{track_uid}"

        if prev_in is None:
            self._prev[roi_entry_id] = currently_in
            if currently_in:
                events.append(_roi_event("entry", ts, self.geom, track_uid, speed_cls))
        elif currently_in and not prev_in:
            self._prev[roi_entry_id] = True
            events.append(_roi_event("entry", ts, self.geom, track_uid, speed_cls))
        elif not currently_in and prev_in:
            self._prev[roi_entry_id] = False
            events.append(_roi_event("exit", ts, self.geom, track_uid, speed_cls))

        # --- anomaly: stopped vehicle on road ---
        if currently_in and speed_cls == "stopped":
            if track_uid not in self._stopped_since:
                self._stopped_since[track_uid] = frame_mono
            else:
                stopped_s = frame_mono - self._stopped_since[track_uid]
                if stopped_s >= STOPPED_THRESHOLD_S:
                    # emit once, then reset so it doesn't fire every frame
                    self._stopped_since.pop(track_uid)
                    events.append({
                        "ts":              ts,
                        "camera_id":       self.geom.camera_id,
                        "track_uid":       track_uid,
                        "event_type":      "anomaly_candidate",
                        "event_subtype":   "stopped_vehicle_on_road",
                        "roi_id":          self.geom.roi_id() or None,
                        "direction":       None,
                        "speed_class":     "stopped",
                        "speed_kmh_est":   None,
                        "speed_calibrated": 0,
                        "confidence":      0.7,
                        "payload_json":    json.dumps({"stopped_s": round(stopped_s, 1)}),
                    })
        else:
            self._stopped_since.pop(track_uid, None)

        return events

    def cleanup_track(self, track_uid: str):
        """Remove state for a finalized track."""
        self._prev.pop(track_uid, None)
        self._prev.pop(f"__roi_{track_uid}", None)
        self._stopped_since.pop(track_uid, None)


def _roi_event(etype: str, ts: str, geom: CameraGeometry,
               track_uid: str, speed_cls: Optional[str]) -> dict:
    return {
        "ts":              ts,
        "camera_id":       geom.camera_id,
        "track_uid":       track_uid,
        "event_type":      etype,
        "event_subtype":   None,
        "roi_id":          geom.roi_id() or None,
        "direction":       None,
        "speed_class":     speed_cls,
        "speed_kmh_est":   None,
        "speed_calibrated": 0,
        "confidence":      1.0,
        "payload_json":    None,
    }
