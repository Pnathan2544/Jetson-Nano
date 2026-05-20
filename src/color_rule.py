"""
Rule-based vehicle color classifier.

Pipeline per crop:
  1. Shrink bbox to inner 60% (drop roof edge, tires, door edges)
  2. Convert BGR → Lab
  3. Mask out near-black (shadows/tires) and near-white low-chroma (sky/glass)
  4. Compute mean Lab of surviving pixels (falls back to full crop if < 200 px survive)
  5. Nearest-neighbor lookup in the palette → top-3 with L2-distance-derived confidence
"""

import json
import numpy as np
import cv2
from typing import Optional

# Lab palette — (L, a, b) tuned for outdoor Thai daylight conditions
# L in [0,100], a/b in [-128,127]
_PALETTE = [
    ("white",       np.array([92.,  -1.,   4.])),
    ("silver",      np.array([72.,  -1.,  -1.])),
    ("gray",        np.array([55.,   0.,   0.])),
    ("dark_gray",   np.array([38.,   0.,   0.])),
    ("black",       np.array([18.,   0.,   0.])),
    ("red",         np.array([42.,  46.,  24.])),
    ("dark_red",    np.array([30.,  36.,  14.])),
    ("maroon",      np.array([28.,  26.,  10.])),
    ("blue",        np.array([38.,  10., -32.])),
    ("dark_blue",   np.array([25.,   6., -22.])),
    ("green",       np.array([42., -28.,  18.])),
    ("yellow",      np.array([82.,  -6.,  65.])),
    ("orange",      np.array([62.,  28.,  46.])),
    ("brown",       np.array([38.,  15.,  18.])),
    ("beige",       np.array([78.,   4.,  18.])),
    ("gold",        np.array([68.,   3.,  40.])),
    ("purple",      np.array([30.,  20., -25.])),
]

# distance → confidence mapping (soft sigmoid)
def _dist_to_conf(d: float, scale: float = 20.0) -> float:
    return float(np.exp(-d / scale))


def classify_color(
    frame_bgr: np.ndarray,
    bbox_xyxy,
    calib_json: Optional[dict] = None,
) -> dict:
    """
    Args:
        frame_bgr:  full frame in BGR
        bbox_xyxy:  (x1, y1, x2, y2) in pixels
        calib_json: optional per-camera calibration dict
                    {"lab_affine": {"L_scale":1.0,"L_offset":0,"a_offset":0,"b_offset":0}}

    Returns dict:
        {
            "label": "dark_gray",
            "confidence": 0.71,
            "top_k": [["dark_gray",0.71],["gray",0.18],["black",0.11]],
            "method": "calibrated_lab",
            "calib_tier": 0
        }
    """
    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame_bgr.shape[1], x2), min(frame_bgr.shape[0], y2)

    w, h = x2 - x1, y2 - y1
    if w < 10 or h < 10:
        return _unknown_result()

    # shrink to inner region: drop top 15% (roof), bottom 15% (road/tires),
    # left/right 10% (door edges → background bleed)
    ix1 = x1 + int(w * 0.10)
    ix2 = x2 - int(w * 0.10)
    iy1 = y1 + int(h * 0.15)
    iy2 = y2 - int(h * 0.15)
    crop = frame_bgr[iy1:iy2, ix1:ix2]

    if crop.size == 0:
        return _unknown_result()

    # BGR → Lab (OpenCV uses L in [0,255], a/b in [0,255] centered at 128)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    L_raw = lab[:, :, 0] * (100.0 / 255.0)
    a_raw = lab[:, :, 1] - 128.0
    b_raw = lab[:, :, 2] - 128.0

    # mask: keep pixels that are neither near-black shadows nor near-white glass/sky
    mask = (L_raw > 18.0) & ~((L_raw > 80.0) & (np.abs(a_raw) < 6) & (np.abs(b_raw) < 8))
    n_valid = int(mask.sum())

    if n_valid < 200:
        # fall back to full crop mean
        L_mean = float(L_raw.mean())
        a_mean = float(a_raw.mean())
        b_mean = float(b_raw.mean())
    else:
        L_mean = float(L_raw[mask].mean())
        a_mean = float(a_raw[mask].mean())
        b_mean = float(b_raw[mask].mean())

    # apply per-camera calibration affine if available
    calib_tier = 0
    if calib_json:
        aff = calib_json.get("lab_affine", {})
        L_mean = L_mean * aff.get("L_scale", 1.0) + aff.get("L_offset", 0.0)
        a_mean = a_mean + aff.get("a_offset", 0.0)
        b_mean = b_mean + aff.get("b_offset", 0.0)
        calib_tier = calib_json.get("tier", 1)

    sample = np.array([L_mean, a_mean, b_mean])

    # L2 distances to all palette entries
    dists = [(name, float(np.linalg.norm(sample - ref))) for name, ref in _PALETTE]
    dists.sort(key=lambda x: x[1])

    top3 = [[name, round(_dist_to_conf(d), 4)] for name, d in dists[:3]]
    # normalise top-3 confidences to sum=1
    total = sum(c for _, c in top3)
    if total > 0:
        top3 = [[n, round(c / total, 4)] for n, c in top3]

    return {
        "label":      top3[0][0],
        "confidence": top3[0][1],
        "top_k":      top3,
        "method":     "calibrated_lab" if calib_json else "lab",
        "calib_tier": calib_tier,
    }


def _unknown_result() -> dict:
    return {
        "label":      "unknown",
        "confidence": 0.0,
        "top_k":      [["unknown", 1.0]],
        "method":     "lab",
        "calib_tier": 0,
    }


def load_calib(calib_json_str: Optional[str]) -> Optional[dict]:
    if not calib_json_str:
        return None
    try:
        return json.loads(calib_json_str)
    except (json.JSONDecodeError, TypeError):
        return None
