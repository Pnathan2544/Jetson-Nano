"""YOLOv8 preprocessing and postprocessing helpers."""

import cv2
import numpy as np


COCO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def letterbox(frame_bgr, new_shape=320, color=(114, 114, 114)):
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    shape = frame_bgr.shape[:2]  # height, width
    new_h, new_w = int(new_shape[0]), int(new_shape[1])
    ratio = min(float(new_h) / shape[0], float(new_w) / shape[1])

    resized_w = int(round(shape[1] * ratio))
    resized_h = int(round(shape[0] * ratio))
    pad_w = new_w - resized_w
    pad_h = new_h - resized_h
    pad_w_half = pad_w / 2.0
    pad_h_half = pad_h / 2.0

    if (shape[1], shape[0]) != (resized_w, resized_h):
        frame_bgr = cv2.resize(frame_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(pad_h_half - 0.1))
    bottom = int(round(pad_h_half + 0.1))
    left = int(round(pad_w_half - 0.1))
    right = int(round(pad_w_half + 0.1))
    out = cv2.copyMakeBorder(frame_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return out, ratio, (pad_w_half, pad_h_half)


def preprocess_yolov8(frame_bgr, imgsz, dtype=np.float32):
    image, ratio, pad = letterbox(frame_bgr, imgsz)
    image = image[:, :, ::-1].transpose(2, 0, 1)  # BGR HWC to RGB CHW
    image = np.ascontiguousarray(image, dtype=dtype)
    image /= 255.0
    return image[None, :, :, :], ratio, pad


def postprocess_yolov8(output, orig_shape, ratio, pad, conf_threshold=0.35, iou_threshold=0.45):
    pred = np.asarray(output)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        pred = pred.reshape((-1, pred.shape[-1]))

    # YOLOv8 export is usually (84, N); convert to (N, 84).
    if pred.shape[0] in (84, 85):
        pred = pred.T
    elif pred.shape[1] not in (84, 85) and pred.shape[0] < pred.shape[1] and pred.shape[0] <= 256:
        pred = pred.T

    pred = pred.astype(np.float32, copy=False)
    if pred.shape[1] < 6:
        return []

    boxes_xywh = pred[:, :4]
    scores = pred[:, 4:]

    # Tolerate YOLOv5-style objectness if an 85-channel output appears.
    if scores.shape[1] == 81:
        objectness = scores[:, :1]
        scores = scores[:, 1:] * objectness

    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(scores.shape[0]), class_ids]

    vehicle_mask = np.zeros(class_ids.shape[0], dtype=bool)
    for class_id in COCO_VEHICLE_CLASSES:
        vehicle_mask |= class_ids == class_id
    conf_mask = confidences >= float(conf_threshold)
    keep_mask = vehicle_mask & conf_mask

    if not np.any(keep_mask):
        return []

    boxes_xywh = boxes_xywh[keep_mask]
    class_ids = class_ids[keep_mask]
    confidences = confidences[keep_mask]

    x = boxes_xywh[:, 0]
    y = boxes_xywh[:, 1]
    w = boxes_xywh[:, 2]
    h = boxes_xywh[:, 3]
    boxes = np.stack((x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0), axis=1)

    pad_w, pad_h = pad
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / ratio

    orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h - 1)

    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    if not np.any(valid):
        return []

    boxes = boxes[valid]
    class_ids = class_ids[valid]
    confidences = confidences[valid]

    keep = nms_by_class(boxes, confidences, class_ids, float(iou_threshold))
    detections = []
    for idx in keep:
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        class_id = int(class_ids[idx])
        detections.append({
            "bbox_xyxy": (x1, y1, x2, y2),
            "cx": 0.5 * (x1 + x2),
            "cy": 0.5 * (y1 + y2),
            "conf": float(confidences[idx]),
            "class_id": class_id,
            "det_class": COCO_VEHICLE_CLASSES[class_id],
        })

    return detections


def nms_by_class(boxes, scores, class_ids, iou_threshold):
    keep = []
    for class_id in np.unique(class_ids):
        idxs = np.where(class_ids == class_id)[0]
        idxs = idxs[np.argsort(scores[idxs])[::-1]]

        while idxs.size > 0:
            current = idxs[0]
            keep.append(int(current))
            if idxs.size == 1:
                break

            rest = idxs[1:]
            overlaps = iou_one_to_many(boxes[current], boxes[rest])
            idxs = rest[overlaps <= iou_threshold]

    keep.sort(key=lambda i: float(scores[i]), reverse=True)
    return keep


def iou_one_to_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-9)
