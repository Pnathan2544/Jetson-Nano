"""
Judge analysis script — answers Q1-Q11 from the DB.

Run:
    python notebook/analysis.py --db data/pipeline.db

Or import and call individual functions:
    from notebook.analysis import connect, q1_count_by_camera
"""

import argparse
import json
import sqlite3
from pathlib import Path
from datetime import datetime


# ── connection ──────────────────────────────────────────────────────────────

def connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def _rows(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params).fetchall()]


def _print_table(rows: list[dict], title: str):
    if not rows:
        print(f"\n{title}\n  (no data)")
        return
    keys = list(rows[0].keys())
    widths = {k: max(len(k), max(len(str(r[k] or "")) for r in rows)) for k in keys}
    header = "  ".join(k.ljust(widths[k]) for k in keys)
    sep    = "  ".join("-" * widths[k]  for k in keys)
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")
    print(header)
    print(sep)
    for r in rows:
        print("  ".join(str(r[k] or "").ljust(widths[k]) for k in keys))
    print(f"  ({len(rows)} rows)")


# ── Q1: vehicle count by camera ─────────────────────────────────────────────

def q1_count_by_camera(con) -> list[dict]:
    return _rows(con, """
        SELECT camera_id, role AS camera_role, COUNT(*) AS n_tracks
        FROM vw_vehicle_pass
        GROUP BY camera_id
        ORDER BY n_tracks DESC
    """)


# ── Q2: breakdown by vehicle type (stable tracks only) ──────────────────────

def q2_type_breakdown(con) -> list[dict]:
    return _rows(con, """
        SELECT vehicle_type, COUNT(*) AS n, ROUND(AVG(vehicle_type_conf),3) AS avg_conf
        FROM track
        WHERE is_stable = 1 AND vehicle_type IS NOT NULL
        GROUP BY vehicle_type
        ORDER BY n DESC
    """)


# ── Q3: color distribution with calibration tier ────────────────────────────

def q3_color_distribution(con) -> list[dict]:
    return _rows(con, """
        SELECT color, color_calib_tier, color_method,
               COUNT(*) AS n, ROUND(AVG(color_conf),3) AS avg_conf
        FROM track
        WHERE is_stable = 1 AND color IS NOT NULL AND color != 'unknown'
        GROUP BY color, color_calib_tier
        ORDER BY n DESC
    """)


# ── Q4: top brands (conf-filtered) ──────────────────────────────────────────

def q4_top_brands(con) -> list[dict]:
    return _rows(con, """
        SELECT brand, COUNT(*) AS n, ROUND(AVG(brand_conf),3) AS avg_conf
        FROM track
        WHERE is_stable = 1 AND brand IS NOT NULL AND brand != 'unknown'
        GROUP BY brand
        ORDER BY n DESC
        LIMIT 15
    """)


# ── Q5a: speed-class distribution on main road ──────────────────────────────

def q5a_speed_class(con, camera_id: str = "cam_01") -> list[dict]:
    return _rows(con, """
        SELECT speed_class, COUNT(*) AS n
        FROM event
        WHERE camera_id = ? AND speed_class IS NOT NULL
        GROUP BY speed_class
        ORDER BY n DESC
    """, (camera_id,))


# ── Q5b: avg km/h per minute (calibrated only) ──────────────────────────────

def q5b_avg_speed_per_minute(con, camera_id: str = "cam_01") -> list[dict]:
    return _rows(con, """
        SELECT substr(ts,1,16) AS minute,
               ROUND(AVG(speed_kmh_est),1) AS avg_kmh,
               COUNT(*) AS n_events
        FROM event
        WHERE camera_id = ? AND speed_calibrated = 1 AND speed_kmh_est IS NOT NULL
        GROUP BY minute
        ORDER BY minute
    """, (camera_id,))


# ── Q6: congestion periods ──────────────────────────────────────────────────

def q6_congestion(con) -> list[dict]:
    return _rows(con, """
        SELECT ts, camera_id, vehicle_count,
               avg_speed_score, occupancy, congestion_level
        FROM congestion_snapshot
        WHERE congestion_level IN ('moderate','heavy')
        ORDER BY occupancy DESC
        LIMIT 20
    """)


# ── Q7: anomaly candidates ──────────────────────────────────────────────────

def q7_anomalies(con) -> list[dict]:
    return _rows(con, """
        SELECT ts, camera_id, event_subtype, confidence, payload_json
        FROM event
        WHERE event_type = 'anomaly_candidate'
        ORDER BY confidence DESC
    """)


# ── Q8: search for a specific vehicle ───────────────────────────────────────

def q8_search_vehicle(con, vehicle_type: str = "car", color: str = "white",
                      ts_from: str = "", ts_to: str = "") -> list[dict]:
    clauses = ["vehicle_type = ?", "color LIKE ?"]
    params  = [vehicle_type, f"%{color}%"]
    if ts_from:
        clauses.append("first_seen_ts >= ?")
        params.append(ts_from)
    if ts_to:
        clauses.append("first_seen_ts <= ?")
        params.append(ts_to)
    where = " AND ".join(clauses)
    return _rows(con, f"""
        SELECT track_uid, camera_id, camera_role, first_seen_ts,
               color, vehicle_type, brand, final_confidence
        FROM vw_vehicle_pass
        WHERE {where}
        ORDER BY first_seen_ts
    """, params)


# ── Q9: cross-camera path for a global track ────────────────────────────────

def q9_global_track_path(con, global_track_id: str) -> list[dict]:
    return _rows(con, """
        SELECT s.seg_order, s.track_uid, t.camera_id, c.role,
               s.seg_start_ts, s.seg_end_ts, g.association_conf
        FROM global_track_segment s
        JOIN track  t ON t.track_uid  = s.track_uid
        JOIN camera c ON c.camera_id  = t.camera_id
        JOIN global_track g ON g.global_track_id = s.global_track_id
        WHERE s.global_track_id = ?
        ORDER BY s.seg_order
    """, (global_track_id,))


# ── Q10: pipeline health ────────────────────────────────────────────────────

def q10_health(con) -> list[dict]:
    return _rows(con, """
        SELECT * FROM vw_health_summary ORDER BY avg_inf_fps
    """)


# ── Q11: system incidents ───────────────────────────────────────────────────

def q11_incidents(con) -> list[dict]:
    return _rows(con, """
        SELECT ts, jetson_id, camera_id, event_type, severity, detail
        FROM system_event
        WHERE severity IN ('warn','error','fatal')
        ORDER BY ts
    """)


# ── summary dashboard ────────────────────────────────────────────────────────

def summary(con):
    print("\n" + "═"*60)
    print("  VEHICLE ANALYTICS — JUDGE DASHBOARD")
    print("═"*60)

    _print_table(q1_count_by_camera(con),  "Q1  Vehicles detected per camera")
    _print_table(q2_type_breakdown(con),   "Q2  Vehicle type breakdown (stable tracks)")
    _print_table(q3_color_distribution(con),"Q3  Color distribution + calibration tier")
    _print_table(q4_top_brands(con),       "Q4  Top brands (confidence ≥ floor)")
    _print_table(q5a_speed_class(con),     "Q5a Speed class distribution — cam_01 (main road)")
    _print_table(q6_congestion(con),       "Q6  Congestion periods (moderate / heavy)")
    _print_table(q7_anomalies(con),        "Q7  Anomaly candidates")
    _print_table(q10_health(con),          "Q10 Pipeline health summary")
    _print_table(q11_incidents(con),       "Q11 System incidents (warn / error / fatal)")

    # quick totals
    totals = _rows(con, """
        SELECT
            COUNT(*)                                    AS total_tracks,
            SUM(is_stable)                              AS stable_tracks,
            COUNT(DISTINCT camera_id)                   AS cameras,
            ROUND(AVG(duration_s),2)                    AS avg_duration_s,
            SUM(CASE WHEN color='unknown' THEN 1 ELSE 0 END) AS unknown_color,
            SUM(CASE WHEN brand='unknown' THEN 1 ELSE 0 END) AS unknown_brand
        FROM track
    """)
    _print_table(totals, "SUMMARY totals")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/pipeline.db")
    parser.add_argument("--query", default="summary",
                        help="summary | q1 | q2 | q3 | q4 | q5a | q5b | q6 | q7 | q8 | q9 | q10 | q11")
    parser.add_argument("--camera", default="cam_01", help="camera_id for Q5a/Q5b")
    parser.add_argument("--global-track", default=None, help="global_track_id for Q9")
    parser.add_argument("--type",  default="car",   help="vehicle type for Q8")
    parser.add_argument("--color", default="white",  help="color for Q8")
    parser.add_argument("--from",  default="",      dest="ts_from", help="ISO ts for Q8")
    parser.add_argument("--to",    default="",      dest="ts_to",   help="ISO ts for Q8")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"DB not found: {db_path}")
        raise SystemExit(1)

    con = connect(str(db_path))

    dispatch = {
        "summary": lambda: summary(con),
        "q1":  lambda: _print_table(q1_count_by_camera(con),  "Q1 Count by camera"),
        "q2":  lambda: _print_table(q2_type_breakdown(con),   "Q2 Type breakdown"),
        "q3":  lambda: _print_table(q3_color_distribution(con),"Q3 Color distribution"),
        "q4":  lambda: _print_table(q4_top_brands(con),       "Q4 Top brands"),
        "q5a": lambda: _print_table(q5a_speed_class(con, args.camera), "Q5a Speed class"),
        "q5b": lambda: _print_table(q5b_avg_speed_per_minute(con, args.camera), "Q5b Speed/min"),
        "q6":  lambda: _print_table(q6_congestion(con),       "Q6 Congestion"),
        "q7":  lambda: _print_table(q7_anomalies(con),        "Q7 Anomalies"),
        "q8":  lambda: _print_table(q8_search_vehicle(con, args.type, args.color, args.ts_from, args.ts_to), "Q8 Search"),
        "q9":  lambda: _print_table(q9_global_track_path(con, args.global_track or ""), "Q9 Path"),
        "q10": lambda: _print_table(q10_health(con),          "Q10 Health"),
        "q11": lambda: _print_table(q11_incidents(con),       "Q11 Incidents"),
    }

    fn = dispatch.get(args.query)
    if fn is None:
        print(f"Unknown query: {args.query}. Choices: {', '.join(dispatch)}")
        raise SystemExit(1)
    fn()
    con.close()
