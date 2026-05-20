"""
Entry point for the vehicle analytics pipeline.

Examples:
    # PC/dev path using Ultralytics predict() plus the lightweight tracker
    python main.py --camera cam_01 --source vdo1_20260519_194455_2min.mp4 --backend ultralytics

    # Jetson path using a TensorRT engine
    python3 main.py --config configs/jetson_one_camera.json --backend tensorrt \
        --engine models/yolov8n_320_b1_fp16.engine --camera cam_01 --interval 5

    # Process all cameras defined in config sequentially
    python main.py --all

    # Process all cameras in parallel
    python main.py --all --parallel
"""

import argparse
import json
import logging
import sys
import threading
from datetime import datetime, timezone, timedelta
from pathlib import Path

from src.db import DB
from src.pipeline import CameraPipeline

TZ_TH = timezone(timedelta(hours=7))
BASE = Path(__file__).parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")


def load_config(config_path):
    data = json.loads(config_path.read_text())
    if "cameras" not in data:
        raise ValueError("config must contain a top-level 'cameras' list")
    return data


def load_cameras(config_path):
    return load_config(config_path)["cameras"]


def resolve_project_path(path_value):
    if not path_value:
        return path_value
    path_text = str(path_value)
    if "://" in path_text:
        return path_text
    path = Path(path_text)
    if path.is_absolute():
        return str(path)
    return str(BASE / path)


def build_runtime_config(config, args):
    detector = dict(config.get("detector") or {})
    tracker = dict(config.get("tracker") or {})

    backend = args.backend or detector.get("backend") or "ultralytics"
    detector["backend"] = backend

    if args.imgsz is not None:
        detector["imgsz"] = args.imgsz
    elif "imgsz" not in detector:
        detector["imgsz"] = 320 if backend == "tensorrt" else 416

    if args.conf_threshold is not None:
        detector["conf_threshold"] = args.conf_threshold
    else:
        detector.setdefault("conf_threshold", 0.35)

    if args.iou_threshold is not None:
        detector["iou_threshold"] = args.iou_threshold
    else:
        detector.setdefault("iou_threshold", 0.45)

    if backend == "tensorrt":
        engine_path = args.engine or detector.get("engine_path") or "models/yolov8n_320_b1_fp16.engine"
        detector["engine_path"] = resolve_project_path(engine_path)
    elif backend == "ultralytics":
        model_path = args.model or detector.get("model_path") or "yolov8n.pt"
        detector["model_path"] = resolve_project_path(model_path)
        detector["device"] = args.device
    else:
        raise ValueError("Unsupported backend: {}".format(backend))

    if args.tracker_iou is not None:
        tracker["iou_threshold"] = args.tracker_iou
    else:
        tracker.setdefault("iou_threshold", 0.25)

    if args.tracker_max_missed is not None:
        tracker["max_missed"] = args.tracker_max_missed
    else:
        tracker.setdefault("max_missed", 5)

    if args.tracker_min_hits is not None:
        tracker["min_hits"] = args.tracker_min_hits
    else:
        tracker.setdefault("min_hits", 1)

    return {
        "detector": detector,
        "tracker": tracker,
    }


def upsert_camera_config(db, cfg):
    """Register camera + ROI zone in DB from config dict."""
    row = dict(cfg)
    row["created_at"] = datetime.now(TZ_TH).isoformat(timespec="milliseconds")
    # remove keys not in the camera table
    for k in ("annotation_file", "source", "enabled"):
        row.pop(k, None)
    db.upsert_camera(row)

    # ROI zone from annotation file if present
    ann_path = cfg.get("annotation_file")
    ann_fs_path = Path(resolve_project_path(ann_path)) if ann_path else None
    if ann_fs_path and ann_fs_path.exists():
        ann = json.loads(ann_fs_path.read_text())
        roi_pts = ann.get("roi") or []
        if roi_pts:
            db.upsert_roi_zone({
                "roi_id": f"{cfg['camera_id']}_roi",
                "camera_id": cfg["camera_id"],
                "roi_name": "main_roi",
                "roi_type": "analytics",
                "polygon_json": json.dumps([[p["x"], p["y"]] for p in roi_pts]),
                "metadata_json": None,
            })


def run_camera(cfg, db, source, runtime_config, device="auto"):
    ann = resolve_project_path(cfg.get("annotation_file", ""))
    source = resolve_project_path(source)
    pipeline = CameraPipeline(
        cfg,
        db,
        annotation_path=ann,
        device=device,
        runtime_config=runtime_config,
    )
    pipeline.run(source)


def parse_args():
    parser = argparse.ArgumentParser(description="Vehicle analytics pipeline")
    parser.add_argument("--config", "--cameras", dest="config", default="configs/cameras.json",
                        help="Path to pipeline config JSON")
    parser.add_argument("--camera", "--camera-id", dest="camera", default=None,
                        help="Run only this camera_id")
    parser.add_argument("--source", default=None,
                        help="Override video/RTSP source for --camera")
    parser.add_argument("--all", action="store_true",
                        help="Process all cameras in config")
    parser.add_argument("--parallel", action="store_true",
                        help="Run cameras in parallel threads")
    parser.add_argument("--no-parallel", action="store_true",
                        help="Force sequential execution")
    parser.add_argument("--db", default="data/pipeline.db",
                        help="SQLite output path")
    parser.add_argument("--interval", "--detector-interval", dest="interval", type=int, default=None,
                        help="Override detector_interval for selected cameras")

    parser.add_argument("--backend", choices=["ultralytics", "tensorrt"], default=None,
                        help="Detector backend override")
    parser.add_argument("--model", default=None,
                        help="Ultralytics model path for PC/dev backend")
    parser.add_argument("--engine", default=None,
                        help="TensorRT engine path for Jetson backend")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Detector input size")
    parser.add_argument("--conf-threshold", "--conf", dest="conf_threshold", type=float, default=None,
                        help="Detector confidence threshold")
    parser.add_argument("--iou-threshold", "--iou", dest="iou_threshold", type=float, default=None,
                        help="Detector NMS IoU threshold")
    parser.add_argument("--tracker-iou", type=float, default=None,
                        help="Lightweight tracker IoU matching threshold")
    parser.add_argument("--tracker-max-missed", type=int, default=None,
                        help="Lightweight tracker missed detection-cycle limit")
    parser.add_argument("--tracker-min-hits", type=int, default=None,
                        help="Minimum hits before emitting a new tracker ID")
    parser.add_argument("--device", default="auto",
                        help="PC/dev Ultralytics device: auto, cpu, cuda, cuda:0, or 0")
    return parser.parse_args()


def main():
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = BASE / config_path
    if not config_path.exists():
        log.error("config not found: %s", config_path)
        sys.exit(1)

    try:
        config = load_config(config_path)
        runtime_config = build_runtime_config(config, args)
    except ValueError as exc:
        log.error("%s", exc)
        sys.exit(1)

    cameras = config["cameras"]
    cameras = [c for c in cameras if c.get("enabled", True)]

    if args.camera:
        cameras = [c for c in cameras if c["camera_id"] == args.camera]
        if not cameras:
            log.error("camera_id '%s' not found in %s", args.camera, config_path)
            sys.exit(1)
        if args.source:
            cameras[0] = dict(cameras[0], source=args.source)
    elif not args.all:
        parser_hint = "Use --camera CAMERA_ID or --all."
        log.info(parser_hint)
        print(parser_hint)
        sys.exit(0)

    if args.interval:
        cameras = [dict(c, detector_interval=args.interval) for c in cameras]

    db_path = Path(args.db)
    if not db_path.is_absolute():
        db_path = BASE / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = DB(str(db_path))
    log.info("DB: %s", db_path)
    log.info("detector: %s", runtime_config["detector"])
    log.info("tracker: %s", runtime_config["tracker"])

    for cfg in cameras:
        upsert_camera_config(db, cfg)

    config_runtime = config.get("runtime") or {}
    run_parallel = bool(config_runtime.get("parallel", False) or args.parallel)
    if args.no_parallel:
        run_parallel = False

    if run_parallel and len(cameras) > 1:
        threads = []
        for cfg in cameras:
            source = resolve_project_path(cfg.get("source") or cfg.get("rtsp_url", ""))
            if not source:
                log.warning("[%s] no source configured, skipping", cfg["camera_id"])
                continue
            t = threading.Thread(
                target=run_camera,
                args=(cfg, db, source, runtime_config, args.device),
                name=cfg["camera_id"],
                daemon=False,
            )
            threads.append(t)

        log.info("starting %d cameras in parallel", len(threads))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for cfg in cameras:
            source = resolve_project_path(cfg.get("source") or cfg.get("rtsp_url", ""))
            if not source:
                log.warning("[%s] no source configured, skipping", cfg["camera_id"])
                continue
            log.info("processing camera %s <- %s", cfg["camera_id"], source)
            run_camera(cfg, db, source, runtime_config, args.device)

    db.close()
    log.info("pipeline complete - DB: %s", db_path)


if __name__ == "__main__":
    main()
