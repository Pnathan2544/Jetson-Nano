PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
PRAGMA temp_store   = MEMORY;
PRAGMA cache_size   = -20000;

-- ============================================================
-- 1. camera
-- ============================================================
CREATE TABLE IF NOT EXISTS camera (
    camera_id           TEXT PRIMARY KEY,
    jetson_id           TEXT NOT NULL,
    role                TEXT NOT NULL,
    location_label      TEXT,
    width               INT  NOT NULL,
    height              INT  NOT NULL,
    input_fps_target    REAL NOT NULL,
    detector_interval   INT  NOT NULL DEFAULT 1,
    rtsp_url            TEXT,
    color_calib_tier    INT  NOT NULL DEFAULT 0,
    color_calib_json    TEXT,
    speed_calibrated    INT  NOT NULL DEFAULT 0,
    speed_calib_json    TEXT,
    roi_config_json     TEXT,
    line_config_json    TEXT,
    created_at          TEXT NOT NULL
);

-- ============================================================
-- 2. roi_zone
-- ============================================================
CREATE TABLE IF NOT EXISTS roi_zone (
    roi_id          TEXT PRIMARY KEY,
    camera_id       TEXT NOT NULL REFERENCES camera(camera_id),
    roi_name        TEXT NOT NULL,
    roi_type        TEXT NOT NULL,
    polygon_json    TEXT NOT NULL,
    metadata_json   TEXT
);

-- ============================================================
-- 3. track
-- ============================================================
CREATE TABLE IF NOT EXISTS track (
    track_uid           TEXT PRIMARY KEY,
    camera_id           TEXT NOT NULL REFERENCES camera(camera_id),
    jetson_id           TEXT NOT NULL,
    local_track_id      INT  NOT NULL,
    first_seen_ts       TEXT NOT NULL,
    last_seen_ts        TEXT NOT NULL,
    duration_s          REAL NOT NULL,
    n_observations      INT  NOT NULL,
    n_detector_hits     INT  NOT NULL,
    is_stable           INT  NOT NULL DEFAULT 0,
    exit_reason         TEXT NOT NULL DEFAULT 'left_frame',
    vehicle_type        TEXT,
    vehicle_type_conf   REAL,
    color               TEXT,
    color_conf          REAL,
    color_method        TEXT,
    color_calib_tier    INT,
    brand               TEXT,
    brand_conf          REAL,
    brand_method        TEXT,
    model               TEXT,
    model_conf          REAL,
    max_bbox_area_px    REAL,
    avg_bbox_area_px    REAL,
    final_confidence    REAL
);
CREATE INDEX IF NOT EXISTS idx_track_camera_ts ON track(camera_id, first_seen_ts);
CREATE INDEX IF NOT EXISTS idx_track_type      ON track(vehicle_type);
CREATE INDEX IF NOT EXISTS idx_track_color     ON track(color);
CREATE INDEX IF NOT EXISTS idx_track_brand     ON track(brand);

-- ============================================================
-- 4. observation
-- ============================================================
CREATE TABLE IF NOT EXISTS observation (
    obs_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    camera_id       TEXT NOT NULL REFERENCES camera(camera_id),
    track_uid       TEXT NOT NULL,
    frame_id        INT  NOT NULL,
    source          TEXT NOT NULL DEFAULT 'detector',
    bbox_x          REAL NOT NULL,
    bbox_y          REAL NOT NULL,
    bbox_w          REAL NOT NULL,
    bbox_h          REAL NOT NULL,
    centroid_x      REAL NOT NULL,
    centroid_y      REAL NOT NULL,
    detector_class  TEXT,
    detector_conf   REAL,
    tracker_conf    REAL,
    in_roi_ids      TEXT,
    speed_px_s      REAL,
    speed_class     TEXT
);
CREATE INDEX IF NOT EXISTS idx_obs_track     ON observation(track_uid, ts);
CREATE INDEX IF NOT EXISTS idx_obs_camera_ts ON observation(camera_id, ts);

-- ============================================================
-- 5. attribute_observation
-- ============================================================
CREATE TABLE IF NOT EXISTS attribute_observation (
    attr_obs_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    track_uid       TEXT NOT NULL,
    attribute       TEXT NOT NULL,
    label           TEXT NOT NULL,
    confidence      REAL NOT NULL,
    top_k_json      TEXT NOT NULL,
    method          TEXT NOT NULL,
    bbox_area_px    REAL,
    used_in_final   INT  NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_attr_track ON attribute_observation(track_uid, attribute);

-- ============================================================
-- 6. event
-- ============================================================
CREATE TABLE IF NOT EXISTS event (
    event_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  TEXT NOT NULL,
    camera_id           TEXT NOT NULL REFERENCES camera(camera_id),
    track_uid           TEXT,
    event_type          TEXT NOT NULL,
    event_subtype       TEXT,
    roi_id              TEXT,
    direction           TEXT,
    speed_class         TEXT,
    speed_kmh_est       REAL,
    speed_calibrated    INT  NOT NULL DEFAULT 0,
    confidence          REAL,
    payload_json        TEXT
);
CREATE INDEX IF NOT EXISTS idx_event_camera_ts ON event(camera_id, ts);
CREATE INDEX IF NOT EXISTS idx_event_type      ON event(event_type, event_subtype);
CREATE INDEX IF NOT EXISTS idx_event_track     ON event(track_uid);

-- ============================================================
-- 7. congestion_snapshot
-- ============================================================
CREATE TABLE IF NOT EXISTS congestion_snapshot (
    snapshot_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  TEXT NOT NULL,
    camera_id           TEXT NOT NULL REFERENCES camera(camera_id),
    roi_id              TEXT,
    window_s            REAL NOT NULL,
    vehicle_count       INT  NOT NULL,
    avg_speed_score     REAL,
    avg_speed_kmh       REAL,
    median_speed_kmh    REAL,
    stopped_count       INT  NOT NULL DEFAULT 0,
    occupancy           REAL NOT NULL DEFAULT 0,
    flow_per_min        REAL NOT NULL DEFAULT 0,
    congestion_level    TEXT NOT NULL DEFAULT 'normal',
    speed_calibrated    INT  NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_congestion_camera_ts ON congestion_snapshot(camera_id, ts);

-- ============================================================
-- 8. system_metrics
-- ============================================================
CREATE TABLE IF NOT EXISTS system_metrics (
    metrics_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    jetson_id       TEXT NOT NULL,
    camera_id       TEXT,
    input_fps       REAL,
    decoded_fps     REAL,
    inference_fps   REAL,
    tracker_fps     REAL,
    output_fps      REAL,
    dropped_frames  INT,
    cpu_percent     REAL,
    mem_used_mb     REAL,
    mem_total_mb    REAL,
    gpu_temp_c      REAL,
    nvdec_active    INT,
    clock_offset_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_metrics_jetson_ts ON system_metrics(jetson_id, ts);

-- ============================================================
-- 9. system_event
-- ============================================================
CREATE TABLE IF NOT EXISTS system_event (
    sys_event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    jetson_id       TEXT NOT NULL,
    camera_id       TEXT,
    severity        TEXT NOT NULL DEFAULT 'info',
    event_type      TEXT NOT NULL,
    detail          TEXT,
    payload_json    TEXT
);
CREATE INDEX IF NOT EXISTS idx_sys_event_ts   ON system_event(ts);
CREATE INDEX IF NOT EXISTS idx_sys_event_type ON system_event(event_type);

-- ============================================================
-- 10. global_track
-- ============================================================
CREATE TABLE IF NOT EXISTS global_track (
    global_track_id     TEXT PRIMARY KEY,
    n_segments          INT  NOT NULL DEFAULT 1,
    first_ts            TEXT NOT NULL,
    last_ts             TEXT NOT NULL,
    final_vehicle_type  TEXT,
    final_color         TEXT,
    final_brand         TEXT,
    final_model         TEXT,
    association_method  TEXT NOT NULL DEFAULT 'topology_time_color_type',
    association_conf    REAL NOT NULL DEFAULT 0
);

-- ============================================================
-- 11. global_track_segment
-- ============================================================
CREATE TABLE IF NOT EXISTS global_track_segment (
    seg_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    global_track_id     TEXT NOT NULL REFERENCES global_track(global_track_id),
    track_uid           TEXT NOT NULL REFERENCES track(track_uid),
    seg_order           INT  NOT NULL,
    entry_event_id      INT,
    exit_event_id       INT,
    seg_start_ts        TEXT NOT NULL,
    seg_end_ts          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_seg_global ON global_track_segment(global_track_id, seg_order);

-- ============================================================
-- Convenience views
-- ============================================================
CREATE VIEW IF NOT EXISTS vw_vehicle_pass AS
SELECT
    t.track_uid, t.camera_id, c.role AS camera_role,
    t.first_seen_ts, t.last_seen_ts, t.duration_s,
    t.vehicle_type, t.vehicle_type_conf,
    t.color, t.color_conf, t.color_method, t.color_calib_tier,
    t.brand, t.brand_conf, t.brand_method,
    t.model, t.model_conf,
    t.final_confidence, t.is_stable
FROM track t JOIN camera c ON c.camera_id = t.camera_id;

CREATE VIEW IF NOT EXISTS vw_flow_per_minute AS
SELECT camera_id, substr(ts,1,16) AS minute, COUNT(*) AS n_crossings
FROM event WHERE event_type IN ('line_crossing','entry','exit')
GROUP BY camera_id, minute;

CREATE VIEW IF NOT EXISTS vw_health_summary AS
SELECT jetson_id, camera_id,
    AVG(inference_fps)          AS avg_inf_fps,
    MIN(inference_fps)          AS min_inf_fps,
    AVG(dropped_frames)         AS avg_dropped,
    MAX(mem_used_mb)            AS peak_mem_mb,
    MAX(gpu_temp_c)             AS peak_temp_c,
    MAX(ABS(clock_offset_ms))   AS max_clock_drift_ms
FROM system_metrics GROUP BY jetson_id, camera_id;
