-- VoxCash Week 2: structured data model (SQLite)
-- Four entities: denominations (lookup), sessions, frames, scan_events.
-- One session has many frames; one session has many scan events;
-- each scan event points to one denomination and to the frame that confirmed it.

DROP TABLE IF EXISTS scan_events;
DROP TABLE IF EXISTS frames;
DROP TABLE IF EXISTS sessions;
DROP TABLE IF EXISTS denominations;

CREATE TABLE denominations (
    denom_id     INTEGER PRIMARY KEY,          -- value in denars, e.g. 500
    label        TEXT NOT NULL UNIQUE,         -- spoken label, e.g. "500 denars"
    hue_min      INTEGER NOT NULL,             -- lower bound of the dominant hue band (0-179, OpenCV scale)
    hue_max      INTEGER NOT NULL,             -- upper bound of the dominant hue band
    CHECK (hue_min >= 0 AND hue_max <= 179 AND hue_min < hue_max)
);

CREATE TABLE sessions (
    session_id     TEXT PRIMARY KEY,           -- e.g. "S01"
    scenario       TEXT NOT NULL,              -- short description of what the session simulates
    expected_total INTEGER NOT NULL,           -- total computed by hand (ground truth)
    created_at     TEXT NOT NULL               -- ISO timestamp of generation
);

CREATE TABLE frames (
    frame_id      TEXT NOT NULL,               -- unique frame key, e.g. "S01_F0007"
    session_id    TEXT NOT NULL REFERENCES sessions(session_id),
    seq           INTEGER NOT NULL,            -- order of the frame within the session
    brightness    REAL,                        -- mean pixel value 0-255 (NULL = sensor value missing)
    blur_var      REAL,                        -- Laplacian variance, higher = sharper (NULL = missing)
    mean_hue      REAL,                        -- dominant hue 0-179 (NULL = missing)
    saturation    REAL,                        -- mean saturation 0-255 (NULL = missing)
    true_label    TEXT NOT NULL,               -- ground truth: "10".."2000" or "no_bill"
    side          TEXT,                        -- "front", "back", or NULL for no_bill
    gesture       TEXT CHECK (gesture IN ('tap', 'double_tap', 'long_press') OR gesture IS NULL),
                                               -- user gesture made right after this frame, if any
    PRIMARY KEY (frame_id)
);

CREATE TABLE scan_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL REFERENCES sessions(session_id),
    frame_id      TEXT NOT NULL REFERENCES frames(frame_id),  -- frame on which the bill was confirmed
    denom_id      INTEGER REFERENCES denominations(denom_id), -- NULL for undo / reset events
    action        TEXT NOT NULL CHECK (action IN ('add', 'undo', 'reset')),
    running_total INTEGER NOT NULL             -- total after this event
);
