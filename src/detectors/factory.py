"""Detector backend factory.

Imports are intentionally lazy. Jetson deployments must be able to import the
pipeline without importing PC-only packages such as torch or ultralytics.
"""


def build_detector(config):
    config = dict(config or {})
    backend = config.get("backend", "ultralytics")

    if backend == "ultralytics":
        from .ultralytics_detector import UltralyticsDetector

        return UltralyticsDetector(
            model_path=config.get("model_path", "yolov8n.pt"),
            imgsz=int(config.get("imgsz", 416)),
            conf_threshold=float(config.get("conf_threshold", 0.35)),
            iou_threshold=float(config.get("iou_threshold", 0.45)),
            device=config.get("device"),
            half=bool(config.get("half", False)),
        )

    if backend == "tensorrt":
        from .tensorrt_yolo_detector import TensorRTYoloDetector

        engine_path = config.get("engine_path")
        if not engine_path:
            raise ValueError("TensorRT detector requires engine_path")

        return TensorRTYoloDetector(
            engine_path=engine_path,
            imgsz=int(config.get("imgsz", 320)),
            conf_threshold=float(config.get("conf_threshold", 0.35)),
            iou_threshold=float(config.get("iou_threshold", 0.45)),
        )

    raise ValueError("Unsupported detector backend: {}".format(backend))

