"""
Confidence-weighted majority vote over attribute_observation rows.

Called once at track finalization for each attribute (color, type, brand, model).
Weights each observation by:
    w = min(bbox_area_px / 10000, 1.5) * confidence

Returns the winning label and normalised confidence.
Marks contributing observations with used_in_final=1 in DB.
"""

import json
from collections import defaultdict
from typing import Optional
from src.track_manager import TrackState

BRAND_CONF_FLOOR  = 0.50   # below this → emit 'unknown'
COLOR_CONF_FLOOR  = 0.30
TYPE_CONF_FLOOR   = 0.35

_FLOORS = {
    "color":  COLOR_CONF_FLOOR,
    "brand":  BRAND_CONF_FLOOR,
    "type":   TYPE_CONF_FLOOR,
    "model":  0.60,
}


def vote(attr_obs_rows):
    """
    Args:
        attr_obs_rows: list of attribute_observation dicts for ONE attribute

    Returns:
        (label, normalised_confidence, n_obs_used)
    """
    if not attr_obs_rows:
        return ("unknown", 0.0, 0)

    attribute = attr_obs_rows[0].get("attribute", "color")
    floor = _FLOORS.get(attribute, 0.40)

    score = defaultdict(float)
    used = 0

    for obs in attr_obs_rows:
        area = obs.get("bbox_area_px") or 0.0
        conf = obs.get("confidence", 0.0)
        label = obs.get("label", "unknown")
        w = min(area / 10000.0, 1.5) * conf
        score[label] += w
        used += 1

    if not score:
        return ("unknown", 0.0, 0)

    best_label = max(score, key=score.__getitem__)
    total = sum(score.values())
    norm_conf = score[best_label] / total if total > 0 else 0.0

    if norm_conf < floor:
        return ("unknown", norm_conf, used)

    return (best_label, round(norm_conf, 4), used)


def finalize_track_attributes(
    track: TrackState,
    db,
    ts: str,
) -> dict:
    """
    Run votes for color, type, brand, model.
    Write attribute_observation rows with used_in_final flag.
    Return a dict of the winning attributes for population into the track row.
    """
    by_attr = defaultdict(list)
    for obs in track.attr_obs:
        by_attr[obs["attribute"]].append(obs)

    result = {}

    for attribute in ("color", "brand", "type", "model"):
        rows = by_attr.get(attribute, [])
        label, conf, n_used = vote(rows)

        # write attribute_observation rows and mark used_in_final
        for i, obs in enumerate(rows):
            obs_copy = dict(obs)
            obs_copy["used_in_final"] = 1 if i < n_used else 0
            db.push("attribute_observation", obs_copy)

        result[attribute] = {
            "label":      label,
            "confidence": conf,
            "method":     rows[0].get("method", "unknown") if rows else "none",
        }

    # type falls back to primary detector class if no secondary obs
    if not by_attr.get("type"):
        det_class = track.dominant_class()
        if det_class:
            result["type"] = {
                "label":      det_class,
                "confidence": round(track.mean_conf(), 4),
                "method":     "primary_detector",
            }
        else:
            result["type"] = {"label": "unknown", "confidence": 0.0, "method": "none"}

    return result


def build_track_row(track: TrackState, attrs: dict, exit_reason: str = "left_frame") -> dict:
    """Assemble the complete `track` table row dict."""
    color  = attrs.get("color",  {})
    brand  = attrs.get("brand",  {})
    vtype  = attrs.get("type",   {})
    model  = attrs.get("model",  {})

    return {
        "track_uid":          track.track_uid,
        "camera_id":          track.camera_id,
        "jetson_id":          track.jetson_id,
        "local_track_id":     track.local_track_id,
        "first_seen_ts":      track.first_seen_ts,
        "last_seen_ts":       track.last_seen_ts,
        "duration_s":         round(track.duration_s(), 3),
        "n_observations":     track.n_observations,
        "n_detector_hits":    track.n_detector_hits,
        "is_stable":          int(track.is_stable),
        "exit_reason":        exit_reason,
        "vehicle_type":       vtype.get("label"),
        "vehicle_type_conf":  vtype.get("confidence"),
        "color":              color.get("label"),
        "color_conf":         color.get("confidence"),
        "color_method":       color.get("method"),
        "color_calib_tier":   None,
        "brand":              brand.get("label", "unknown"),
        "brand_conf":         brand.get("confidence", 0.0),
        "brand_method":       brand.get("method", "stub"),
        "model":              model.get("label", "unknown"),
        "model_conf":         model.get("confidence", 0.0),
        "max_bbox_area_px":   round(track.max_bbox_area(), 1),
        "avg_bbox_area_px":   round(track.avg_bbox_area(), 1),
        "final_confidence":   round(
            (vtype.get("confidence", 0) + color.get("confidence", 0)) / 2.0, 4
        ),
    }
