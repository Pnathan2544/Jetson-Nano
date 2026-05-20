"""
SQLite batched writer.

All pipeline threads call push(table, row_dict).
A background thread commits in batches of BATCH_SIZE rows
or every BATCH_INTERVAL_MS milliseconds, whichever comes first.
"""

import sqlite3
import threading
import queue
import time
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

BATCH_SIZE       = 200
BATCH_INTERVAL_S = 0.5
SCHEMA_FILE      = Path(__file__).parent.parent / "sql" / "schema.sql"

# column lists per table (insertion order matters for executemany)
_COLUMNS = {
    "camera": [
        "camera_id","jetson_id","role","location_label","width","height",
        "input_fps_target","detector_interval","rtsp_url",
        "color_calib_tier","color_calib_json","speed_calibrated","speed_calib_json",
        "roi_config_json","line_config_json","created_at",
    ],
    "roi_zone": ["roi_id","camera_id","roi_name","roi_type","polygon_json","metadata_json"],
    "track": [
        "track_uid","camera_id","jetson_id","local_track_id",
        "first_seen_ts","last_seen_ts","duration_s",
        "n_observations","n_detector_hits","is_stable","exit_reason",
        "vehicle_type","vehicle_type_conf",
        "color","color_conf","color_method","color_calib_tier",
        "brand","brand_conf","brand_method",
        "model","model_conf",
        "max_bbox_area_px","avg_bbox_area_px","final_confidence",
    ],
    "observation": [
        "ts","camera_id","track_uid","frame_id","source",
        "bbox_x","bbox_y","bbox_w","bbox_h","centroid_x","centroid_y",
        "detector_class","detector_conf","tracker_conf",
        "in_roi_ids","speed_px_s","speed_class",
    ],
    "attribute_observation": [
        "ts","track_uid","attribute","label","confidence",
        "top_k_json","method","bbox_area_px","used_in_final",
    ],
    "event": [
        "ts","camera_id","track_uid","event_type","event_subtype",
        "roi_id","direction","speed_class","speed_kmh_est","speed_calibrated",
        "confidence","payload_json",
    ],
    "congestion_snapshot": [
        "ts","camera_id","roi_id","window_s","vehicle_count",
        "avg_speed_score","avg_speed_kmh","median_speed_kmh",
        "stopped_count","occupancy","flow_per_min","congestion_level","speed_calibrated",
    ],
    "system_metrics": [
        "ts","jetson_id","camera_id","input_fps","decoded_fps","inference_fps",
        "tracker_fps","output_fps","dropped_frames",
        "cpu_percent","mem_used_mb","mem_total_mb","gpu_temp_c",
        "nvdec_active","clock_offset_ms",
    ],
    "system_event": [
        "ts","jetson_id","camera_id","severity","event_type","detail","payload_json",
    ],
    "global_track": [
        "global_track_id","n_segments","first_ts","last_ts",
        "final_vehicle_type","final_color","final_brand","final_model",
        "association_method","association_conf",
    ],
    "global_track_segment": [
        "global_track_id","track_uid","seg_order",
        "entry_event_id","exit_event_id","seg_start_ts","seg_end_ts",
    ],
}


def _make_insert(table: str) -> str:
    cols = _COLUMNS[table]
    placeholders = ",".join("?" * len(cols))
    return f"INSERT OR IGNORE INTO {table} ({','.join(cols)}) VALUES ({placeholders})"


def _row_to_tuple(table: str, row: dict) -> tuple:
    return tuple(
        json.dumps(v) if isinstance(v, (dict, list)) else v
        for v in (row.get(c) for c in _COLUMNS[table])
    )


class DB:
    def __init__(self, db_path: str):
        self._path = db_path
        self._queue: queue.Queue = queue.Queue()
        self._stop  = threading.Event()
        self._con   = None

        self._init_schema()

        self._thread = threading.Thread(target=self._write_loop, daemon=True, name="db-writer")
        self._thread.start()

    # ------------------------------------------------------------------
    def _init_schema(self):
        con = sqlite3.connect(self._path)
        con.executescript(SCHEMA_FILE.read_text())
        con.commit()
        con.close()

    # ------------------------------------------------------------------
    def push(self, table: str, row: dict):
        """Thread-safe: enqueue one row for async writing."""
        self._queue.put((table, row))

    def upsert_camera(self, row: dict):
        """Synchronous — called once at startup before the write loop is busy."""
        con = sqlite3.connect(self._path)
        cols = _COLUMNS["camera"]
        placeholders = ",".join("?" * len(cols))
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != "camera_id")
        sql = (
            f"INSERT INTO camera ({','.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(camera_id) DO UPDATE SET {updates}"
        )
        con.execute(sql, _row_to_tuple("camera", row))
        con.commit()
        con.close()

    def upsert_roi_zone(self, row: dict):
        con = sqlite3.connect(self._path)
        cols = _COLUMNS["roi_zone"]
        placeholders = ",".join("?" * len(cols))
        updates = ",".join(f"{c}=excluded.{c}" for c in cols if c != "roi_id")
        sql = (
            f"INSERT INTO roi_zone ({','.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(roi_id) DO UPDATE SET {updates}"
        )
        con.execute(sql, _row_to_tuple("roi_zone", row))
        con.commit()
        con.close()

    # ------------------------------------------------------------------
    def flush(self):
        """Block until the queue is empty and the last batch is written."""
        self._queue.join()

    def close(self):
        self.flush()
        self._stop.set()
        self._thread.join(timeout=5)

    # ------------------------------------------------------------------
    def _write_loop(self):
        con = sqlite3.connect(self._path, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")

        pending = []
        deadline = time.monotonic() + BATCH_INTERVAL_S

        while not self._stop.is_set():
            # collect from queue up to batch limit or interval
            try:
                timeout = max(0.0, deadline - time.monotonic())
                item = self._queue.get(timeout=timeout)
                pending.append(item)
                self._queue.task_done()
            except queue.Empty:
                pass

            if pending and (len(pending) >= BATCH_SIZE or time.monotonic() >= deadline):
                self._commit_batch(con, pending)
                pending.clear()
                deadline = time.monotonic() + BATCH_INTERVAL_S

        # drain remaining on shutdown
        while not self._queue.empty():
            try:
                pending.append(self._queue.get_nowait())
                self._queue.task_done()
            except queue.Empty:
                break
        if pending:
            self._commit_batch(con, pending)

        con.close()

    def _commit_batch(self, con: sqlite3.Connection, items: list):
        by_table = {}
        for table, row in items:
            by_table.setdefault(table, []).append(_row_to_tuple(table, row))

        try:
            with con:
                for table, rows in by_table.items():
                    sql = _make_insert(table)
                    con.executemany(sql, rows)
            log.debug("committed %d rows across %d tables", len(items), len(by_table))
        except sqlite3.Error as exc:
            log.error("DB commit failed: %s", exc)
