"""Small dependency-free IoU tracker.

This tracker replaces Ultralytics model.track() IDs for the first Jetson
deployment path. It only emits current detections with stable integer IDs.
"""


class _Track:
    def __init__(self, track_id, detection):
        self.track_id = track_id
        self.bbox_xyxy = detection["bbox_xyxy"]
        self.centroid = (detection["cx"], detection["cy"])
        self.det_class = detection["det_class"]
        self.hits = 1
        self.missed = 0
        self.age = 1

    def update(self, detection):
        self.bbox_xyxy = detection["bbox_xyxy"]
        self.centroid = (detection["cx"], detection["cy"])
        self.det_class = detection["det_class"]
        self.hits += 1
        self.missed = 0
        self.age += 1

    def mark_missed(self):
        self.missed += 1
        self.age += 1


class LightweightTracker:
    def __init__(self, iou_threshold=0.25, max_missed=5, min_hits=1):
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.min_hits = int(min_hits)
        self._next_id = 1
        self._tracks = {}

    def reset(self):
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections):
        detections = list(detections or [])
        if not detections:
            self._mark_all_missed()
            return []

        existing_track_ids = set(self._tracks.keys())
        candidates = []
        for track_id, track in self._tracks.items():
            for det_idx, det in enumerate(detections):
                if det.get("det_class") != track.det_class:
                    continue
                score = iou(track.bbox_xyxy, det["bbox_xyxy"])
                if score >= self.iou_threshold:
                    candidates.append((score, track_id, det_idx))

        candidates.sort(reverse=True)
        used_tracks = set()
        used_detections = set()
        output_by_det = {}

        for score, track_id, det_idx in candidates:
            if track_id in used_tracks or det_idx in used_detections:
                continue
            track = self._tracks[track_id]
            track.update(detections[det_idx])
            used_tracks.add(track_id)
            used_detections.add(det_idx)
            if track.hits >= self.min_hits:
                output_by_det[det_idx] = with_id(detections[det_idx], track_id)

        for det_idx, det in enumerate(detections):
            if det_idx in used_detections:
                continue
            track_id = self._next_id
            self._next_id += 1
            self._tracks[track_id] = _Track(track_id, det)
            if self.min_hits <= 1:
                output_by_det[det_idx] = with_id(det, track_id)

        for track_id in existing_track_ids - used_tracks:
            track = self._tracks.get(track_id)
            if track is None:
                continue
            track.mark_missed()
            if track.missed > self.max_missed:
                self._tracks.pop(track_id, None)

        return [output_by_det[idx] for idx in sorted(output_by_det.keys())]

    def _mark_all_missed(self):
        for track_id in list(self._tracks.keys()):
            track = self._tracks[track_id]
            track.mark_missed()
            if track.missed > self.max_missed:
                self._tracks.pop(track_id, None)


def with_id(detection, track_id):
    out = dict(detection)
    out["id"] = int(track_id)
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union
