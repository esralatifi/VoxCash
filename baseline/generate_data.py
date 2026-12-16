"""
VoxCash Week 2: synthetic dataset generator.

No real camera data is used. Each session is a short scripted "story"
(for example: scan a 500, remove it, scan a 100), and every step is turned
into a few frames with random but realistic feature values.

Outputs (in data/):
  synthetic_frames.csv   one row per camera frame (includes deliberate duplicates and missing values)
  sessions.csv           one row per session with the total expected by hand

Run:  python generate_data.py
The random seed is fixed, so the same files are produced every time.
"""
import csv
import os
import random
from datetime import datetime

SEED = 42
OUT_DIR = "data"

# Placeholder hue bands (OpenCV hue scale 0-179). One band per denomination.
# These are NOT measured from real notes yet; they will be calibrated on real
# denar photos later. They only need to be non-overlapping for the baseline.
HUE_BANDS = {
    10: (0, 12),
    50: (18, 30),
    100: (36, 48),
    200: (54, 66),
    500: (72, 84),
    1000: (90, 102),
    2000: (108, 120),
}

FIELDS = ["frame_id", "session_id", "seq", "brightness", "blur_var",
          "mean_hue", "saturation", "true_label", "side", "gesture"]


def bill_frame(rng, denom, condition="normal"):
    lo, hi = HUE_BANDS[denom]
    center = (lo + hi) / 2
    f = {
        "brightness": rng.uniform(110, 190),
        "blur_var": rng.uniform(150, 400),
        "mean_hue": rng.uniform(center - 4, center + 4),
        "saturation": rng.uniform(80, 160),
    }
    if condition == "dark":
        f["brightness"] = rng.uniform(5, 40)
    elif condition == "blurry":
        f["blur_var"] = rng.uniform(20, 80)
    return f


def empty_frame(rng):
    # Empty hand / table: low colour saturation, any hue.
    return {
        "brightness": rng.uniform(90, 200),
        "blur_var": rng.uniform(100, 400),
        "mean_hue": rng.uniform(0, 179),
        "saturation": rng.uniform(5, 30),
    }


# Each session: (scenario text, list of steps, expected total worked out by hand).
# Steps:
#   ("bill", denom, side, n_frames, condition)
#   ("none", n_frames)
#   ("covered", n_frames)          lens covered, brightness 0
#   ("missing", n_frames)          sensor values missing (blank cells)
#   ("gesture", name)              attached to the previous frame
#   ("dup", k)                     duplicate the last k rows in the CSV
SESSIONS = [
    ("S01", "Normal use: 500, 100, 1000 with the bill removed in between", [
        ("none", 4), ("bill", 500, "front", 8, "normal"), ("none", 4),
        ("bill", 100, "back", 8, "normal"), ("none", 4),
        ("bill", 1000, "front", 8, "normal"), ("none", 4), ("gesture", "tap"),
    ], 1600),
    ("S02", "Every denomination scanned once", [
        step for d in [10, 50, 100, 200, 500, 1000, 2000]
        for step in (("bill", d, "front", 7, "normal"), ("none", 4))
    ], 3860),
    ("S03", "Duplicates: 200 held still for 40 frames, then a 50 whose rows are duplicated in the file", [
        ("none", 3), ("bill", 200, "front", 40, "normal"), ("none", 4),
        ("bill", 50, "back", 7, "normal"), ("dup", 7), ("none", 4),
    ], 250),
    ("S04", "Missing and zero data: covered lens (brightness 0), blank sensor values, then a 100", [
        ("covered", 4), ("missing", 3), ("none", 3),
        ("bill", 100, "front", 8, "normal"), ("none", 4),
    ], 100),
    ("S05", "Empty session: app opened and closed with zero frames", [], 0),
    ("S06", "Edge case: 500 flipped front to back while in view, 2000 undone, then 1000", [
        ("none", 3), ("bill", 500, "front", 6, "normal"), ("bill", 500, "back", 6, "normal"),
        ("none", 4), ("bill", 2000, "front", 7, "normal"), ("none", 4), ("gesture", "double_tap"),
        ("bill", 1000, "back", 7, "normal"), ("none", 4),
    ], 1500),
    ("S07", "Guidance: dark frames, blurry frames, a 200 seen for only 3 frames, then a clean 100", [
        ("bill", 100, "front", 4, "dark"), ("bill", 100, "front", 4, "blurry"), ("none", 4),
        ("bill", 200, "front", 3, "normal"), ("none", 4),
        ("bill", 100, "front", 8, "normal"), ("none", 4),
    ], 100),
    ("S08", "Gestures: undo with nothing scanned, scan a 50, then long-press reset", [
        ("none", 2), ("gesture", "double_tap"), ("bill", 50, "front", 7, "normal"),
        ("none", 4), ("gesture", "long_press"),
    ], 0),
]


def r(x):
    return round(x, 1)


def main():
    rng = random.Random(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, sessions = [], []
    now = datetime(2026, 11, 30, 12, 0, 0).isoformat()

    for sid, scenario, steps, expected in SESSIONS:
        sessions.append({"session_id": sid, "scenario": scenario,
                         "expected_total": expected, "created_at": now})
        seq = 0
        session_rows = []

        def add(feat, label, side):
            nonlocal seq
            seq += 1
            row = {"frame_id": f"{sid}_F{seq:04d}", "session_id": sid, "seq": seq,
                   "true_label": label, "side": side or "", "gesture": ""}
            for k, v in feat.items():
                row[k] = "" if v is None else r(v)
            session_rows.append(row)

        for step in steps:
            kind = step[0]
            if kind == "bill":
                _, d, side, n, cond = step
                for _ in range(n):
                    add(bill_frame(rng, d, cond), str(d), side)
            elif kind == "none":
                for _ in range(step[1]):
                    add(empty_frame(rng), "no_bill", None)
            elif kind == "covered":
                for _ in range(step[1]):
                    f = empty_frame(rng)
                    f["brightness"] = 0.0
                    add(f, "no_bill", None)
            elif kind == "missing":
                for _ in range(step[1]):
                    f = empty_frame(rng)
                    f["blur_var"] = None
                    f["mean_hue"] = None
                    add(f, "no_bill", None)
            elif kind == "gesture":
                session_rows[-1]["gesture"] = step[1]
            elif kind == "dup":
                session_rows.extend(dict(x) for x in session_rows[-step[1]:])
        rows.extend(session_rows)

    with open(os.path.join(OUT_DIR, "synthetic_frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "sessions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "scenario", "expected_total", "created_at"])
        w.writeheader()
        w.writerows(sessions)
    print(f"Wrote {len(rows)} frame rows and {len(sessions)} sessions to {OUT_DIR}/")


if __name__ == "__main__":
    main()
