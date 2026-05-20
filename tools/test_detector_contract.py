"""Smoke-test detector output and lightweight tracker contract."""

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detectors.factory import build_detector
from src.lightweight_tracker import LightweightTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Test detector -> tracker contract")
    parser.add_argument("--backend", choices=["ultralytics", "tensorrt"], required=True)
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--engine", default="models/yolov8n_320_b1_fp16.engine")
    parser.add_argument("--image", required=True)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf-threshold", type=float, default=0.35)
    parser.add_argument("--iou-threshold", type=float, default=0.45)
    parser.add_argument("--repeat", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    image = cv2.imread(str(Path(args.image)))
    if image is None:
        raise SystemExit("could not read image: {}".format(args.image))

    detector_config = {
        "backend": args.backend,
        "imgsz": args.imgsz,
        "conf_threshold": args.conf_threshold,
        "iou_threshold": args.iou_threshold,
    }
    if args.backend == "ultralytics":
        detector_config["model_path"] = args.model
    else:
        detector_config["engine_path"] = args.engine

    detector = build_detector(detector_config)
    tracker = LightweightTracker()

    raw = []
    tracked = []
    for _ in range(max(1, args.repeat)):
        raw = detector.detect(image)
        tracked = tracker.update(raw)

    print("raw detections:", len(raw))
    print("tracked detections:", len(tracked))
    if tracked:
        print("sample:")
        print(json.dumps(tracked[0], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
