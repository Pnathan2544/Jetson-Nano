"""Export YOLOv8 to static ONNX for Jetson TensorRT conversion."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to ONNX")
    parser.add_argument("--model", default="yolov8n.pt", help="Input .pt model path")
    parser.add_argument("--imgsz", type=int, default=320, help="Static square input size")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    parser.add_argument("--batch", type=int, default=1, help="Static batch size")
    parser.add_argument("--no-simplify", action="store_true", help="Disable ONNX simplification")
    return parser.parse_args()


def main():
    args = parse_args()

    from src.device import configure_ultralytics_dir

    configure_ultralytics_dir()
    from ultralytics import YOLO

    model_path = Path(args.model)
    model = YOLO(str(model_path))
    out = model.export(
        format="onnx",
        imgsz=args.imgsz,
        batch=args.batch,
        opset=args.opset,
        dynamic=False,
        simplify=not args.no_simplify,
        nms=False,
    )
    print("exported:", out)
    print("recommended name: yolov8n_{}_b{}_op{}.onnx".format(args.imgsz, args.batch, args.opset))


if __name__ == "__main__":
    main()
