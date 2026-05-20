"""PC/development detector backend using Ultralytics predict()."""


class UltralyticsDetector:
    VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    def __init__(
        self,
        model_path,
        imgsz=416,
        conf_threshold=0.35,
        iou_threshold=0.45,
        device=None,
        half=False,
    ):
        from src.device import configure_ultralytics_dir

        configure_ultralytics_dir()
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = device
        self.half = bool(half)
        self.class_ids = list(self.VEHICLE_CLASSES.keys())

    def detect(self, frame_bgr):
        kwargs = {
            "imgsz": self.imgsz,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "classes": self.class_ids,
            "verbose": False,
        }
        if self.device and self.device != "auto":
            kwargs["device"] = self.device
        if self.half:
            kwargs["half"] = True

        results = self.model.predict(frame_bgr, **kwargs)[0]
        detections = []

        if results.boxes is None:
            return detections

        boxes = results.boxes
        for xyxy, conf, cls in zip(
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy(),
            boxes.cls.cpu().numpy(),
        ):
            class_id = int(cls)
            if class_id not in self.VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = [float(v) for v in xyxy]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            detections.append({
                "bbox_xyxy": (x1, y1, x2, y2),
                "cx": cx,
                "cy": cy,
                "conf": float(conf),
                "class_id": class_id,
                "det_class": self.VEHICLE_CLASSES[class_id],
            })

        return detections
