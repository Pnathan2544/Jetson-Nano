"""Run non-ML frame differencing + Kalman tracking on a video.

Example:
    python tools/run_classical_motion_tracker.py --source input.mp4 --output data/classical_output.mp4
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical_motion import (  # noqa: E402
    FrameDifferencingConfig,
    FrameDifferencingDetector,
    KalmanBoxTracker,
    KalmanTrackerConfig,
)
from src.event_detector import CameraGeometry  # noqa: E402


REFERENCE_FRAMES_BY_VIDEO_PREFIX = {
    "vdo1": "frame_vdo1.jpg",
    "vdo2": "frame_vdo2.jpg",
    "vdo3": "frame_vdo3.jpg",
}


try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classical frame differencing + Kalman tracking for .mp4 files"
    )
    parser.add_argument("--source", required=True, help="Input video path")
    parser.add_argument("--output", default=None, help="Optional annotated output .mp4 path")
    parser.add_argument("--csv", default=None, help="Optional per-frame track CSV path")
    parser.add_argument("--annotation", default=None, help="Optional annotation JSON for ROI filtering")
    parser.add_argument("--reference-frame", default=None, help="Optional fixed background/reference image")
    parser.add_argument(
        "--no-auto-reference-frame",
        action="store_true",
        help="Disable automatic vdo1/vdo2/vdo3 -> frame_vdo*.jpg reference lookup",
    )
    parser.add_argument("--camera-id", default="cam_01", help="Camera ID for annotation JSON")
    parser.add_argument("--start-frame", type=int, default=0, help="Seek to this frame before processing")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after this many frames; 0 means full video")
    parser.add_argument("--display", action="store_true", help="Show an OpenCV preview window")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logging")

    parser.add_argument("--resize-width", type=int, default=960, help="Processing width; 0 disables resizing")
    parser.add_argument("--threshold", type=int, default=25, help="Diff threshold; 0 uses Otsu")
    parser.add_argument("--history-alpha", type=float, default=0.02, help="Background update rate")
    parser.add_argument("--min-area", type=float, default=500.0, help="Minimum moving contour area")
    parser.add_argument("--max-area-ratio", type=float, default=0.35, help="Reject boxes larger than this frame fraction")
    parser.add_argument("--merge-distance", type=int, default=12, help="Merge nearby motion boxes at processing scale")
    parser.add_argument("--dilate-iterations", type=int, default=2, help="Blob dilation iterations")
    parser.add_argument("--no-prev-diff", action="store_true", help="Use only reference/background diff, not previous frame diff")
    parser.add_argument("--draw-detections", action="store_true", help="Draw raw motion boxes as thin gray rectangles")

    parser.add_argument("--max-missed", type=int, default=15, help="Frames to keep a missing Kalman track")
    parser.add_argument("--min-hits", type=int, default=2, help="Hits required before a track is emitted")
    parser.add_argument("--iou-threshold", type=float, default=0.03, help="Minimum IoU for matching")
    parser.add_argument("--distance-threshold", type=float, default=100.0, help="Centroid matching gate in pixels")
    parser.add_argument("--no-predictions", action="store_true", help="Only emit tracks updated by detections")
    return parser.parse_args()


def main():
    args = parse_args()
    source = resolve_project_path(args.source)
    if not source.exists():
        raise SystemExit(f"source not found: {source}")

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"could not open source: {source}")

    if args.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    reference_frame_path = resolve_reference_frame(args.reference_frame, source, args.no_auto_reference_frame)
    reference_frame = None
    if reference_frame_path is not None:
        reference_frame = cv2.imread(str(reference_frame_path))
        if reference_frame is None:
            raise SystemExit(f"could not read reference frame: {reference_frame_path}")

    detector = FrameDifferencingDetector(
        FrameDifferencingConfig(
            resize_width=args.resize_width or None,
            threshold=args.threshold,
            history_alpha=args.history_alpha,
            use_previous_frame=(reference_frame is None and not args.no_prev_diff),
            min_area=args.min_area,
            max_area_ratio=args.max_area_ratio,
            merge_distance=args.merge_distance,
            dilate_iterations=args.dilate_iterations,
        ),
        reference_frame_bgr=reference_frame,
    )
    tracker = KalmanBoxTracker(
        KalmanTrackerConfig(
            max_missed=args.max_missed,
            min_hits=args.min_hits,
            iou_threshold=args.iou_threshold,
            distance_threshold=args.distance_threshold,
            emit_predictions=not args.no_predictions,
        )
    )

    geometry = None
    if args.annotation:
        geometry = CameraGeometry(str(resolve_project_path(args.annotation)), args.camera_id)

    writer = None
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise SystemExit(f"could not open output writer: {output}")

    csv_file = None
    csv_writer = None
    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "frame",
                "track_id",
                "predicted",
                "hits",
                "missed",
                "x1",
                "y1",
                "x2",
                "y2",
                "cx",
                "cy",
                "conf",
                "vx",
                "vy",
            ],
        )
        csv_writer.writeheader()

    processed = 0
    total_detections = 0
    total_track_outputs = 0
    started = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            absolute_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            processed += 1

            detections = detector.detect(frame)
            if geometry is not None:
                detections = [d for d in detections if geometry.in_roi(d["cx"], d["cy"])]

            tracks = tracker.update(detections, dt=1.0 / fps, frame_shape=frame.shape)
            total_detections += len(detections)
            total_track_outputs += len(tracks)

            if csv_writer is not None:
                write_csv_rows(csv_writer, absolute_frame, tracks)

            if writer is not None or args.display:
                annotated = annotate_frame(frame, absolute_frame, detections, tracks, geometry, args.draw_detections)
                if writer is not None:
                    writer.write(annotated)
                if args.display:
                    cv2.imshow("classical motion tracker", annotated)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break

            if not args.quiet and processed % 100 == 0:
                print(
                    "frames={} raw_detections={} track_outputs={} active_tracks={}".format(
                        processed,
                        total_detections,
                        total_track_outputs,
                        tracker.active_count(),
                    )
                )

            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.monotonic() - started
    print("source:", source)
    if reference_frame_path is not None:
        print("reference_frame:", reference_frame_path)
    print("video: {}x{} fps={:.2f} frames={}".format(width, height, fps, total_frames))
    print(
        "processed={} elapsed_s={:.2f} avg_fps={:.2f} raw_detections={} track_outputs={}".format(
            processed,
            elapsed,
            processed / elapsed if elapsed > 0 else 0.0,
            total_detections,
            total_track_outputs,
        )
    )
    if args.output:
        print("annotated_output:", args.output)
    if args.csv:
        print("csv_output:", args.csv)


def resolve_reference_frame(explicit_path: str | None, source: Path, disable_auto: bool) -> Path | None:
    if explicit_path:
        return resolve_project_path(explicit_path)
    if disable_auto:
        return None

    stem = source.stem.lower()
    for prefix, filename in REFERENCE_FRAMES_BY_VIDEO_PREFIX.items():
        if stem.startswith(prefix):
            candidate = resolve_project_path(filename)
            if candidate.exists():
                return candidate
    return None


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path
    return ROOT / path


def write_csv_rows(csv_writer, frame_idx: int, tracks: list[dict]):
    for track in tracks:
        x1, y1, x2, y2 = track["bbox_xyxy"]
        csv_writer.writerow(
            {
                "frame": frame_idx,
                "track_id": track["id"],
                "predicted": int(bool(track.get("predicted"))),
                "hits": track.get("hits", 0),
                "missed": track.get("missed", 0),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "cx": round(track["cx"], 2),
                "cy": round(track["cy"], 2),
                "conf": round(track.get("conf", 0.0), 4),
                "vx": round(track.get("vx", 0.0), 4),
                "vy": round(track.get("vy", 0.0), 4),
            }
        )


def annotate_frame(frame, frame_idx: int, detections: list[dict], tracks: list[dict], geometry, draw_detections: bool):
    out = frame.copy()
    if geometry is not None:
        draw_geometry(out, geometry)

    if draw_detections:
        for det in detections:
            draw_box(out, det["bbox_xyxy"], (160, 160, 160), "motion", 1)

    for track in tracks:
        color = (0, 180, 255) if track.get("predicted") else color_for_id(track["id"])
        suffix = " pred" if track.get("predicted") else ""
        label = "ID {}{}".format(track["id"], suffix)
        draw_box(out, track["bbox_xyxy"], color, label, 2)
        draw_velocity(out, track, color)

    cv2.rectangle(out, (8, 8), (410, 68), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        "frame {}  detections {}  tracks {}".format(frame_idx, len(detections), len(tracks)),
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "classical: frame differencing + Kalman",
        (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    return out


def draw_geometry(frame, geometry):
    if geometry.roi_polygon:
        pts = np.array(geometry.roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 180, 0), thickness=2)
    for line in geometry.lines:
        p1 = (int(line["x1"]), int(line["y1"]))
        p2 = (int(line["x2"]), int(line["y2"]))
        cv2.line(frame, p1, p2, (255, 255, 0), 2)
        cv2.putText(
            frame,
            str(line.get("label", "")),
            p1,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )


def draw_box(frame, box, color, label: str, thickness: int):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    top = max(0, y1 - label_size[1] - baseline - 4)
    cv2.rectangle(
        frame,
        (x1, top),
        (x1 + label_size[0] + 6, top + label_size[1] + baseline + 4),
        color,
        thickness=-1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 3, top + label_size[1] + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def draw_velocity(frame, track: dict, color):
    vx = float(track.get("vx", 0.0))
    vy = float(track.get("vy", 0.0))
    if abs(vx) + abs(vy) < 1e-3:
        return
    start = (int(round(track["cx"])), int(round(track["cy"])))
    end = (int(round(track["cx"] + vx * 0.4)), int(round(track["cy"] + vy * 0.4)))
    cv2.arrowedLine(frame, start, end, color, 2, tipLength=0.25)


def color_for_id(track_id: int):
    palette = [
        (84, 200, 255),
        (80, 220, 120),
        (255, 180, 80),
        (220, 120, 255),
        (120, 180, 255),
        (255, 120, 120),
        (180, 255, 120),
        (255, 220, 80),
    ]
    return palette[int(track_id) % len(palette)]


if __name__ == "__main__":
    main()
