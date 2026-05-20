"""
Inference visualizer — runs the same YOLO+ByteTrack pipeline as main.py
but writes an annotated MP4 instead of writing to the DB.

Usage:
    python visualize.py --source vdo1_20260519_194455_2min.mp4 \
                        --ann vdo1_annotations.json \
                        --out viz_cam01.mp4 \
                        --max-frames 300 \
                        --device cuda

Controls (press key in the preview window if --show is used):
    q  — quit early

Output video shows:
    - Bounding box + track UID (short)
    - Vehicle type  (car / truck / bus / motorcycle)
    - Color label   (from rule-based Lab classifier)
    - Speed class   (stopped / slow / normal / fast)
    - Detector confidence
    - ROI polygon overlay
    - Count-line overlays (in=green, out=red)
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from src.device import configure_ultralytics_dir, select_inference_device

# ── palette for drawing ───────────────────────────────────────────────────────
_TYPE_COLORS = {
    "car":        (100, 220, 100),
    "motorcycle": (220, 200,  60),
    "bus":        ( 60, 180, 240),
    "truck":      (220, 120,  60),
}
_DEFAULT_COLOR = (200, 200, 200)

_SPEED_BADGE = {
    "stopped": ((0,   0, 200), "STP"),
    "slow":    ((0, 180, 200), "SLW"),
    "normal":  ((0, 200, 100), " OK"),
    "fast":    ((0, 120, 255), "FST"),
}

_KEEP_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# ── geometry helpers (same logic as event_detector.py) ────────────────────────

def _point_in_polygon(px, py, polygon):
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


def _cross2d(ax, ay, bx, by):
    return ax * by - ay * bx


def _side(lx1, ly1, lx2, ly2, px, py):
    return _cross2d(lx2 - lx1, ly2 - ly1, px - lx1, py - ly1)


# ── color classifier (inline — same as src/color_rule.py) ────────────────────

_PALETTE = [
    ("white",     np.array([92.,  -1.,   4.])),
    ("silver",    np.array([72.,  -1.,  -1.])),
    ("gray",      np.array([55.,   0.,   0.])),
    ("dark_gray", np.array([38.,   0.,   0.])),
    ("black",     np.array([18.,   0.,   0.])),
    ("red",       np.array([42.,  46.,  24.])),
    ("dark_red",  np.array([30.,  36.,  14.])),
    ("blue",      np.array([38.,  10., -32.])),
    ("dark_blue", np.array([25.,   6., -22.])),
    ("green",     np.array([42., -28.,  18.])),
    ("yellow",    np.array([82.,  -6.,  65.])),
    ("orange",    np.array([62.,  28.,  46.])),
    ("brown",     np.array([38.,  15.,  18.])),
    ("beige",     np.array([78.,   4.,  18.])),
    ("gold",      np.array([68.,   3.,  40.])),
    ("purple",    np.array([30.,  20., -25.])),
]

# BGR swatches for the color label chip
_COLOR_BGR = {
    "white":     (255, 255, 255), "silver":   (192, 192, 192),
    "gray":      (128, 128, 128), "dark_gray":(64,   64,  64),
    "black":     ( 30,  30,  30), "red":      ( 30,  30, 200),
    "dark_red":  ( 10,  10, 140), "blue":     (200,  80,  10),
    "dark_blue": (140,  40,   5), "green":    ( 30, 160,  30),
    "yellow":    ( 20, 220, 220), "orange":   ( 10, 140, 220),
    "brown":     ( 30,  90, 120), "beige":    (150, 210, 220),
    "gold":      ( 10, 200, 200), "purple":   (140,  30, 100),
    "unknown":   ( 80,  80,  80),
}


def _classify_color(frame_bgr, bbox_xyxy):
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)
    w, h = x2 - x1, y2 - y1
    if w < 10 or h < 10:
        return "unknown", 0.0

    ix1 = x1 + int(w * 0.10)
    ix2 = x2 - int(w * 0.10)
    iy1 = y1 + int(h * 0.15)
    iy2 = y2 - int(h * 0.15)
    crop = frame_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return "unknown", 0.0

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0

    mask = (L > 18.0) & ~((L > 80.0) & (np.abs(a) < 6) & (np.abs(b) < 8))
    if mask.sum() < 200:
        sample = np.array([L.mean(), a.mean(), b.mean()])
    else:
        sample = np.array([L[mask].mean(), a[mask].mean(), b[mask].mean()])

    dists = [(name, float(np.linalg.norm(sample - ref))) for name, ref in _PALETTE]
    dists.sort(key=lambda x: x[1])
    best, d = dists[0]
    conf = float(np.exp(-d / 20.0))
    return best, round(conf, 2)


# ── speed helper ──────────────────────────────────────────────────────────────

def _speed_class(px_s: Optional[float]) -> Optional[str]:
    if px_s is None:
        return None
    if px_s < 5:   return "stopped"
    if px_s < 40:  return "slow"
    if px_s < 100: return "normal"
    return "fast"


# ── drawing helpers ───────────────────────────────────────────────────────────

def _draw_overlay_geometry(frame, lines, roi_polygon):
    """Draw ROI polygon and count lines."""
    if roi_polygon:
        pts = np.array(roi_polygon, dtype=np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (0, 200, 255))
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 200, 255), thickness=2)

    for line in lines:
        color = (0, 220, 0) if line["label"] == "in" else (0, 60, 255)
        p1 = (line["x1"], line["y1"])
        p2 = (line["x2"], line["y2"])
        cv2.line(frame, p1, p2, color, 3)
        mid = ((p1[0] + p2[0]) // 2 + 5, (p1[1] + p2[1]) // 2 - 5)
        cv2.putText(frame, line["label"].upper(), mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def _draw_track(frame, tid, bbox, det_class, color_lbl, color_conf, speed_cls, det_conf, in_roi):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    box_color = _TYPE_COLORS.get(det_class, _DEFAULT_COLOR)

    # dim box if outside ROI
    alpha = 1.0 if in_roi else 0.4
    if alpha < 1.0:
        box_color = tuple(int(c * alpha) for c in box_color)

    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # --- label bar above box ---
    short_uid = f"#{tid % 999:03d}"
    speed_txt = ""
    if speed_cls:
        badge = _SPEED_BADGE.get(speed_cls, ((180, 180, 180), "???"))
        speed_txt = badge[1]
        spd_col = badge[0]
    else:
        spd_col = (180, 180, 180)

    label = f"{short_uid} {det_class} {det_conf:.0%}"
    (lw, lh), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    bar_y = max(y1 - lh - 8, 0)
    cv2.rectangle(frame, (x1, bar_y), (x1 + lw + 6, bar_y + lh + 6),
                  box_color, cv2.FILLED)
    cv2.putText(frame, label, (x1 + 3, bar_y + lh + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)

    # --- color chip below label ---
    chip_bgr = _COLOR_BGR.get(color_lbl, (80, 80, 80))
    chip_x, chip_y = x1, bar_y + lh + 8
    cv2.rectangle(frame, (chip_x, chip_y), (chip_x + 14, chip_y + 14),
                  chip_bgr, cv2.FILLED)
    cv2.rectangle(frame, (chip_x, chip_y), (chip_x + 14, chip_y + 14),
                  (0, 0, 0), 1)
    clbl = f"{color_lbl} {color_conf:.0%}"
    cv2.putText(frame, clbl, (chip_x + 18, chip_y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # --- speed badge (bottom-left of box) ---
    if speed_cls:
        cv2.rectangle(frame, (x1, y2 - 16), (x1 + 30, y2), spd_col, cv2.FILLED)
        cv2.putText(frame, speed_txt, (x1 + 2, y2 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)


def _draw_hud(frame, frame_idx, det_count, in_roi_count, inf_fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (340, 60), (30, 30, 30), cv2.FILLED)
    cv2.putText(frame, f"Frame {frame_idx:>6d}  |  InfFPS {inf_fps:4.1f}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 200, 200), 1)
    cv2.putText(frame, f"Detections: {det_count}  |  In-ROI: {in_roi_count}",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 220, 180), 1)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="vdo1_20260519_194455_2min.mp4")
    ap.add_argument("--ann",    default="vdo1_annotations.json",
                    help="Annotation JSON with lines/roi")
    ap.add_argument("--out",    default="viz_output.mp4",
                    help="Output video path")
    ap.add_argument("--interval", type=int, default=2,
                    help="Run YOLO every N frames (same as pipeline)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Stop after N frames (0 = full video)")
    ap.add_argument("--show", action="store_true",
                    help="Show live preview window (needs display)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="auto",
                    help="Inference device: auto, cpu, cuda, cuda:0, or 0")
    ap.add_argument("--scale", type=float, default=0.6,
                    help="Downscale output video (0.6 = 60%% of original)")
    args = ap.parse_args()

    # load annotations
    ann_path = Path(args.ann)
    lines, roi_polygon = [], []
    if ann_path.exists():
        data = json.loads(ann_path.read_text())
        lines = data.get("lines", [])
        roi_pts = data.get("roi") or []
        roi_polygon = [(p["x"], p["y"]) for p in roi_pts]
        print(f"Loaded annotations: {len(lines)} lines, {len(roi_polygon)}-pt ROI")
    else:
        print(f"No annotation file at {ann_path} — ROI/lines disabled")

    # open video
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Cannot open: {args.source}")
        return

    src_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_w = int(src_w * args.scale)
    out_h = int(src_h * args.scale)
    print(f"Source: {src_w}x{src_h} @ {src_fps:.1f} fps  ({total} frames)")
    print(f"Output: {out_w}x{out_h}  ->  {args.out}")

    writer = cv2.VideoWriter(
        args.out,
        cv2.VideoWriter_fourcc(*"mp4v"),
        src_fps,
        (out_w, out_h),
    )

    # load YOLO
    configure_ultralytics_dir()
    from ultralytics import YOLO
    import torch
    selected = select_inference_device(args.device)
    model = YOLO("yolov8n.pt")
    model.to(selected.torch_device)
    print(f"YOLO model loaded on {selected.name} (half={selected.half})")

    # centroid history for speed {track_id: (cx, cy, mono_t)}
    prev_centroids: dict[int, tuple] = {}

    frame_idx   = 0
    inf_count   = 0
    t0          = time.monotonic()
    last_results = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if args.max_frames and frame_idx > args.max_frames:
            break

        do_infer = (frame_idx % args.interval) == 0
        t_inf = time.monotonic()

        if do_infer:
            results = model.track(
                frame,
                persist  = True,
                classes  = list(_KEEP_CLASSES.keys()),
                conf     = args.conf,
                iou      = 0.45,
                device   = selected.ultralytics_device,
                half     = selected.half,
                tracker  = "bytetrack.yaml",
                verbose  = False,
            )
            if selected.torch_device.startswith("cuda"):
                torch.cuda.synchronize()
            last_results = results
            inf_count += 1

        results = last_results

        # draw geometry
        vis = frame.copy()
        _draw_overlay_geometry(vis, lines, roi_polygon)

        det_count    = 0
        in_roi_count = 0

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            ids   = boxes.id

            for i in range(len(ids)):
                cls_idx = int(boxes.cls[i].item())
                if cls_idx not in _KEEP_CLASSES:
                    continue

                tid  = int(ids[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                conf   = float(boxes.conf[i].item())
                det_class = _KEEP_CLASSES[cls_idx]
                det_count += 1

                # speed
                now = time.monotonic()
                speed_cls = None
                if tid in prev_centroids:
                    pcx, pcy, pt = prev_centroids[tid]
                    dt = now - pt
                    if dt > 0:
                        px_s = math.hypot(cx - pcx, cy - pcy) / dt
                        speed_cls = _speed_class(px_s)
                prev_centroids[tid] = (cx, cy, now)

                # color
                color_lbl, color_conf = _classify_color(frame, (x1, y1, x2, y2))

                # ROI check
                in_roi = _point_in_polygon(cx, cy, roi_polygon) if roi_polygon else True
                if in_roi:
                    in_roi_count += 1

                _draw_track(vis, tid, (x1, y1, x2, y2), det_class,
                            color_lbl, color_conf, speed_cls, conf, in_roi)

        elapsed = time.monotonic() - t0
        inf_fps = inf_count / elapsed if elapsed > 0 else 0
        _draw_hud(vis, frame_idx, det_count, in_roi_count, inf_fps)

        # scale down for output
        if args.scale != 1.0:
            vis = cv2.resize(vis, (out_w, out_h))

        writer.write(vis)

        if args.show:
            cv2.imshow("Inference Preview", vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if frame_idx % 50 == 0:
            pct = f"{frame_idx/total*100:.1f}%" if total else f"{frame_idx}f"
            print(f"  {pct}  frame={frame_idx}  dets={det_count}  inf_fps={inf_fps:.1f}")

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.monotonic() - t0
    print(f"\nDone — {frame_idx} frames in {elapsed:.1f}s  ({frame_idx/elapsed:.1f} fps)")
    print(f"Output saved to: {args.out}")


if __name__ == "__main__":
    main()
