"""
Main per-camera pipeline.

Runs detector inference + lightweight ID tracking on a video file or RTSP
stream, writes all results to the shared DB, and handles the full track
lifecycle.

Usage:
    from src.pipeline import CameraPipeline
    p = CameraPipeline(camera_cfg, db, annotation_path)
    p.run(source)   # blocks until video ends
"""

import time
import json
import logging
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# suppress libavcodec noise (h264 B-frame / co-located POC warnings)
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

from src.db            import DB
from src.track_manager import TrackManager, speed_class
from src.event_detector import CameraGeometry, EventDetector
from src.color_rule    import classify_color, load_calib
from src.attribute_voter import finalize_track_attributes, build_track_row
from src.detectors.factory import build_detector
from src.lightweight_tracker import LightweightTracker

log = logging.getLogger(__name__)

TZ_TH = timezone(timedelta(hours=7))

# Metrics reporting interval in seconds
METRICS_INTERVAL_S = 10.0

# Congestion snapshot interval in seconds
CONGESTION_INTERVAL_S = 30.0


def _parse_start_ts(source: str) -> datetime:
    """Extract video start timestamp from filename, e.g. vdo1_20260519_194455."""
    m = re.search(r"(\d{8})_(\d{6})", Path(source).stem)
    if m:
        dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        return dt.replace(tzinfo=TZ_TH)
    return datetime.now(TZ_TH)


def _ts(base_dt: datetime, elapsed_s: float) -> str:
    from datetime import timedelta as td
    return (base_dt + td(seconds=elapsed_s)).isoformat(timespec="milliseconds")


class CameraPipeline:
    def __init__(
        self,
        camera_cfg: dict,
        db: DB,
        annotation_path: Optional[str] = None,
        device: str = "auto",
        runtime_config: Optional[dict] = None,
    ):
        self.cfg        = camera_cfg
        self.camera_id  = camera_cfg["camera_id"]
        self.jetson_id  = camera_cfg["jetson_id"]
        self.db         = db
        self.calib      = load_calib(camera_cfg.get("color_calib_json"))
        self.det_interval = int(camera_cfg.get("detector_interval", 1))
        self.device_preference = device

        geom = CameraGeometry(
            annotation_path or camera_cfg.get("annotation_file", ""),
            self.camera_id,
        )
        self.geom    = geom
        self.evdet   = EventDetector(geom)
        self.tracker = TrackManager(self.camera_id, self.jetson_id)

        self.runtime_config = runtime_config or {}
        self.detector_config = dict(self.runtime_config.get("detector") or {})
        if not self.detector_config:
            self.detector_config = {
                "backend": "ultralytics",
                "model_path": "yolov8n.pt",
                "imgsz": 416,
                "conf_threshold": 0.35,
                "iou_threshold": 0.45,
            }
        if self.detector_config.get("backend", "ultralytics") == "ultralytics":
            self.detector_config.setdefault("device", device)

        tracker_config = dict(self.runtime_config.get("tracker") or {})
        self.id_tracker = LightweightTracker(
            iou_threshold=tracker_config.get("iou_threshold", 0.25),
            max_missed=tracker_config.get("max_missed", 5),
            min_hits=tracker_config.get("min_hits", 1),
        )

        self._detector = None   # lazy-loaded on first run()

    # ------------------------------------------------------------------
    def _load_detector(self):
        backend = self.detector_config.get("backend", "ultralytics")
        log.info("[%s] loading detector backend=%s", self.camera_id, backend)
        self._detector = build_detector(self.detector_config)

        # Warm-up so the first real frame does not include setup cost.
        try:
            imgsz = int(self.detector_config.get("imgsz", 320))
            dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
            self._detector.detect(dummy)
        except Exception as exc:
            log.debug("[%s] detector warm-up skipped: %s", self.camera_id, exc)

    # ------------------------------------------------------------------
    def run(self, source: str):
        if self._detector is None:
            self._load_detector()

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            log.error("[%s] cannot open source: %s", self.camera_id, source)
            return

        fps_source    = cap.get(cv2.CAP_PROP_FPS) or 10.0
        total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        base_dt       = _parse_start_ts(source)

        log.info(
            "[%s] starting | fps=%.1f total_frames=%d source=%s",
            self.camera_id, fps_source, total_frames, source,
        )

        # write pipeline_start system event
        self.db.push("system_event", {
            "ts":         datetime.now(TZ_TH).isoformat(timespec="milliseconds"),
            "jetson_id":  self.jetson_id,
            "camera_id":  self.camera_id,
            "severity":   "info",
            "event_type": "pipeline_start",
            "detail":     source,
            "payload_json": json.dumps({"fps": fps_source, "total_frames": total_frames}),
        })

        from collections import deque
        frame_idx        = 0
        inference_count  = 0
        dropped_frames   = 0
        t_run_start      = time.monotonic()
        t_last_metrics   = t_run_start
        t_last_congestion = t_run_start
        # rolling window of recent inference durations (seconds) for true inst. FPS
        recent_inf_times = deque(maxlen=120)

        # congestion state
        recent_speed_scores = []
        recent_track_ids = set()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_mono  = time.monotonic()
                elapsed_s   = frame_idx / fps_source
                ts          = _ts(base_dt, elapsed_s)
                frame_idx  += 1
                do_infer    = (frame_idx % self.det_interval) == 0

                if not do_infer:
                    # still update tracker with no new detections → tracks persist
                    self.tracker.update(ts, frame_mono, [])
                    self._flush_finalized(ts)
                    continue

                # ── inference ──────────────────────────────────────────
                try:
                    t_inf_start = time.monotonic()
                    raw_detections = self._detector.detect(frame)
                    detections = self.id_tracker.update(raw_detections)
                    inference_count += 1
                    recent_inf_times.append(time.monotonic() - t_inf_start)
                except Exception as exc:
                    log.warning("[%s] inference error: %s", self.camera_id, exc)
                    dropped_frames += 1
                    continue

                # filter to ROI
                detections = [
                    d for d in detections
                    if self.geom.in_roi(d["cx"], d["cy"])
                ]

                # ── update tracker ─────────────────────────────────────
                newly_stable = self.tracker.update(ts, frame_mono, detections)

                # ── per-detection: write observations + events ─────────
                for det in detections:
                    trk = self.tracker.get(det["id"])
                    if trk is None:
                        continue

                    px_s   = trk.current_speed_px_s()
                    spd_cls = speed_class(px_s)

                    # observation row
                    self.db.push("observation", {
                        "ts":            ts,
                        "camera_id":     self.camera_id,
                        "track_uid":     trk.track_uid,
                        "frame_id":      frame_idx,
                        "source":        "detector",
                        "bbox_x":        det["bbox_xyxy"][0],
                        "bbox_y":        det["bbox_xyxy"][1],
                        "bbox_w":        det["bbox_xyxy"][2] - det["bbox_xyxy"][0],
                        "bbox_h":        det["bbox_xyxy"][3] - det["bbox_xyxy"][1],
                        "centroid_x":    det["cx"],
                        "centroid_y":    det["cy"],
                        "detector_class": det["det_class"],
                        "detector_conf":  det["conf"],
                        "tracker_conf":   None,
                        "in_roi_ids":     self.geom.roi_id() if self.geom.in_roi(det["cx"], det["cy"]) else None,
                        "speed_px_s":     round(px_s, 2) if px_s is not None else None,
                        "speed_class":    spd_cls,
                    })

                    # line crossing + ROI entry/exit + anomaly
                    events = self.evdet.process(
                        track_uid    = trk.track_uid,
                        cx           = det["cx"],
                        cy           = det["cy"],
                        frame_mono   = frame_mono,
                        speed_px_s   = px_s,
                        speed_cls    = spd_cls,
                        crossed_set  = trk.crossed_lines,
                        ts           = ts,
                    )
                    for ev in events:
                        self.db.push("event", ev)

                    # congestion state
                    score = {"stopped": 0, "slow": 1, "normal": 2, "fast": 3}.get(spd_cls or "normal", 2)
                    recent_speed_scores.append(score)
                    recent_track_ids.add(trk.track_uid)

                # ── secondary attribute inference on newly-stable tracks ─
                for trk in newly_stable:
                    if trk.last_bbox is None:
                        continue
                    color_result = classify_color(frame, trk.last_bbox, self.calib)
                    trk.attr_obs.append({
                        "ts":          ts,
                        "track_uid":   trk.track_uid,
                        "attribute":   "color",
                        "label":       color_result["label"],
                        "confidence":  color_result["confidence"],
                        "top_k_json":  json.dumps(color_result["top_k"]),
                        "method":      color_result["method"],
                        "bbox_area_px": trk.max_bbox_area(),
                        "used_in_final": 0,
                    })
                    # brand stub (replaced with VehicleMakeNet on Nano)
                    trk.attr_obs.append({
                        "ts":          ts,
                        "track_uid":   trk.track_uid,
                        "attribute":   "brand",
                        "label":       "unknown",
                        "confidence":  0.0,
                        "top_k_json":  json.dumps([["unknown", 1.0]]),
                        "method":      "stub",
                        "bbox_area_px": trk.max_bbox_area(),
                        "used_in_final": 0,
                    })

                # ── finalize disappeared tracks ─────────────────────────
                self._flush_finalized(ts)

                # ── periodic metrics ───────────────────────────────────
                now = time.monotonic()
                if now - t_last_metrics >= METRICS_INTERVAL_S:
                    # instantaneous FPS: 1 / mean(recent per-inference latency)
                    if recent_inf_times:
                        avg_inf = sum(recent_inf_times) / len(recent_inf_times)
                        inf_fps = (1.0 / avg_inf) if avg_inf > 0 else 0.0
                    else:
                        inf_fps = 0.0
                    self._write_metrics(ts, inf_fps, dropped_frames, frame_idx, fps_source)
                    t_last_metrics = now
                    dropped_frames = 0

                # ── congestion snapshot ────────────────────────────────
                if now - t_last_congestion >= CONGESTION_INTERVAL_S:
                    self._write_congestion(ts, recent_track_ids, recent_speed_scores)
                    recent_speed_scores.clear()
                    recent_track_ids.clear()
                    t_last_congestion = now

        finally:
            cap.release()
            # flush all remaining tracks
            remaining = self.tracker.finalize_all("pipeline_stop")
            for trk in remaining:
                self._finalize_track(trk, ts if frame_idx > 0 else datetime.now(TZ_TH).isoformat(), "pipeline_stop")

            self.db.push("system_event", {
                "ts":         datetime.now(TZ_TH).isoformat(timespec="milliseconds"),
                "jetson_id":  self.jetson_id,
                "camera_id":  self.camera_id,
                "severity":   "info",
                "event_type": "pipeline_stop",
                "detail":     f"processed {frame_idx} frames, {inference_count} inferences",
                "payload_json": json.dumps({
                    "frames": frame_idx,
                    "inferences": inference_count,
                }),
            })
            log.info("[%s] done | frames=%d inferences=%d", self.camera_id, frame_idx, inference_count)

    # ------------------------------------------------------------------
    def _flush_finalized(self, ts: str):
        for trk in self.tracker.pop_finalized():
            self._finalize_track(trk, ts, "left_frame")

    def _finalize_track(self, trk, ts: str, exit_reason: str):
        attrs = finalize_track_attributes(trk, self.db, ts)
        row   = build_track_row(trk, attrs, exit_reason)
        self.db.push("track", row)
        self.evdet.cleanup_track(trk.track_uid)
        log.debug("[%s] finalized track %s type=%s color=%s",
                  self.camera_id, trk.track_uid,
                  row.get("vehicle_type"), row.get("color"))

    # ------------------------------------------------------------------
    def _write_metrics(self, ts: str, inf_fps: float, dropped: int,
                       frame_idx: int, fps_source: float):
        try:
            import psutil
            proc    = psutil.Process()
            cpu_pct = proc.cpu_percent(interval=None)
            mem_mb  = proc.memory_info().rss / 1024 / 1024
        except ImportError:
            cpu_pct, mem_mb = None, None

        self.db.push("system_metrics", {
            "ts":            ts,
            "jetson_id":     self.jetson_id,
            "camera_id":     self.camera_id,
            "input_fps":     fps_source,
            "decoded_fps":   fps_source,
            "inference_fps": round(inf_fps, 2),
            "tracker_fps":   fps_source,
            "output_fps":    None,
            "dropped_frames": dropped,
            "cpu_percent":   cpu_pct,
            "mem_used_mb":   round(mem_mb, 1) if mem_mb else None,
            "mem_total_mb":  None,
            "gpu_temp_c":    None,
            "nvdec_active":  None,
            "clock_offset_ms": None,
        })

    # ------------------------------------------------------------------
    def _write_congestion(self, ts: str, track_ids: set, speed_scores: list):
        if not speed_scores:
            return

        n      = len(speed_scores)
        avg_sc = sum(speed_scores) / n
        stopped = speed_scores.count(0)
        occupancy = min(len(track_ids) / 20.0, 1.0)   # rough: 20 vehicles = 100%

        if avg_sc < 0.5 and occupancy > 0.3:
            level = "heavy"
        elif avg_sc < 1.2 and occupancy > 0.15:
            level = "moderate"
        elif avg_sc > 2.5 and occupancy > 0.1:
            level = "high_flow_no_congestion"
        else:
            level = "normal"

        self.db.push("congestion_snapshot", {
            "ts":             ts,
            "camera_id":      self.camera_id,
            "roi_id":         self.geom.roi_id() or None,
            "window_s":       CONGESTION_INTERVAL_S,
            "vehicle_count":  len(track_ids),
            "avg_speed_score": round(avg_sc, 3),
            "avg_speed_kmh":  None,
            "median_speed_kmh": None,
            "stopped_count":  stopped,
            "occupancy":      round(occupancy, 4),
            "flow_per_min":   round(len(track_ids) / (CONGESTION_INTERVAL_S / 60.0), 1),
            "congestion_level": level,
            "speed_calibrated": 0,
        })
