"""
VoxCash Week 2: non-AI baseline.

Reads the synthetic frames, cleans them, classifies every frame with fixed
hand-written rules (no machine learning), runs the recognition state machine
that counts each bill once, and stores the results in a SQLite database.

Rules used for each frame (checked in this order):
  1. A sensor value is missing (blank)      -> frame skipped, "invalid"
  2. brightness < 40                        -> "dark"    -> "I need more light."
  3. blur_var < 100                         -> "blurry"  -> "Hold the bill steady."
  4. saturation < 40                        -> "no_bill" (plain hand or table, no colour)
  5. mean_hue inside a denomination band    -> that denomination
  6. anything else                          -> "unknown" -> "Hold the bill flat and closer to the camera."

State machine:
  SEARCHING  -> same denomination on 5 frames in a row   -> LOCKED (announce once, add once)
  LOCKED     -> 3 "no_bill" frames in a row               -> SEARCHING
  While LOCKED, frames of the same denomination (front or back) are ignored,
  so holding or flipping a bill never counts it twice.

Run:  python baseline.py            (all sessions)
      python baseline.py S03        (one session)
"""
import csv
import os
import sqlite3
import sys

DATA_DIR = "data"
DB_PATH = "voxcash.db"

DARK_THRESHOLD = 40
BLUR_THRESHOLD = 100
SATURATION_THRESHOLD = 40
CONFIRM_FRAMES = 5
RESET_FRAMES = 3
NO_BILL_PROMPT_FRAMES = 10

DENOMINATIONS = [  # (value, hue_min, hue_max)  placeholder bands, see generate_data.py
    (10, 0, 12), (50, 18, 30), (100, 36, 48), (200, 54, 66),
    (500, 72, 84), (1000, 90, 102), (2000, 108, 120),
]
NUMERIC = ["brightness", "blur_var", "mean_hue", "saturation"]


# ---------------------------------------------------------------- preprocessing
def load_frames(path=os.path.join(DATA_DIR, "synthetic_frames.csv")):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def preprocess(rows):
    """Remove duplicate frame_ids, convert numbers, flag missing values.
    Returns (clean_rows, report)."""
    seen, clean = set(), []
    duplicates = missing = 0
    for row in rows:
        if row["frame_id"] in seen:
            duplicates += 1
            continue
        seen.add(row["frame_id"])
        row = dict(row)
        row["seq"] = int(row["seq"])
        row["has_missing"] = False
        for k in NUMERIC:
            v = row.get(k, "")
            if v is None or str(v).strip() == "":
                row[k] = None
                row["has_missing"] = True
            else:
                row[k] = float(v)
        if row["has_missing"]:
            missing += 1
        row["side"] = row.get("side") or None
        row["gesture"] = row.get("gesture") or None
        clean.append(row)
    clean.sort(key=lambda r: (r["session_id"], r["seq"]))
    return clean, {"input_rows": len(rows), "duplicates_removed": duplicates,
                   "rows_with_missing_values": missing, "clean_rows": len(clean)}


# ---------------------------------------------------------------- frame rules
def classify_frame(f):
    if f.get("has_missing"):
        return "invalid"
    if f["brightness"] < DARK_THRESHOLD:
        return "dark"
    if f["blur_var"] < BLUR_THRESHOLD:
        return "blurry"
    if f["saturation"] < SATURATION_THRESHOLD:
        return "no_bill"
    for value, lo, hi in DENOMINATIONS:
        if lo <= f["mean_hue"] <= hi:
            return str(value)
    return "unknown"


GUIDANCE = {
    "dark": "I need more light.",
    "blurry": "Hold the bill steady.",
    "unknown": "Hold the bill flat and closer to the camera.",
}


# ---------------------------------------------------------------- state machine
def run_session(frames):
    """frames: clean frames of ONE session, in order.
    Returns dict with total, spoken messages, events and per-frame predictions."""
    state, candidate, streak, nobill_streak = "SEARCHING", None, 0, 0
    locked_denom = None
    total, history = 0, []          # history = list of added values (for undo)
    spoken, events, predictions = [], [], []
    last_guidance = None
    prompted_no_bill = False

    def say(msg):
        spoken.append(msg)

    if not frames:
        say("No camera frames received. I don't see a bill.")
        return {"total": 0, "spoken": spoken, "events": events, "predictions": predictions}

    for f in frames:
        pred = classify_frame(f)
        predictions.append((f["frame_id"], pred, f["true_label"]))

        if pred == "no_bill":
            nobill_streak += 1
            candidate, streak = None, 0
            if state == "LOCKED" and nobill_streak >= RESET_FRAMES:
                state, locked_denom = "SEARCHING", None
            if state == "SEARCHING" and nobill_streak >= NO_BILL_PROMPT_FRAMES and not prompted_no_bill:
                say("I don't see a bill. Hold one in front of the camera.")
                prompted_no_bill = True
            last_guidance = None
        elif pred in GUIDANCE or pred == "invalid":
            nobill_streak = 0
            candidate, streak = None, 0
            msg = GUIDANCE.get(pred)
            if msg and state == "SEARCHING" and msg != last_guidance:
                say(msg)
                last_guidance = msg
        else:  # a denomination
            nobill_streak = 0
            prompted_no_bill = False
            last_guidance = None
            value = int(pred)
            if state == "LOCKED" and value == locked_denom:
                pass  # same bill still in view (front or back): ignore
            else:
                if value == candidate:
                    streak += 1
                else:
                    candidate, streak = value, 1
                if streak >= CONFIRM_FRAMES:
                    state, locked_denom = "LOCKED", value
                    total += value
                    history.append(value)
                    events.append({"frame_id": f["frame_id"], "denom_id": value,
                                   "action": "add", "running_total": total})
                    say(f"{value} denars. Total: {total:,}. Remove the bill before scanning the next.")
                    candidate, streak = None, 0

        g = f.get("gesture")
        if g == "tap":
            say(f"Total: {total:,} denars.")
        elif g == "double_tap":
            if history:
                removed = history.pop()
                total -= removed
                events.append({"frame_id": f["frame_id"], "denom_id": None,
                               "action": "undo", "running_total": total})
                say(f"Removed {removed} denars. Total: {total:,}.")
            else:
                say("Nothing to undo. Total: 0 denars.")
        elif g == "long_press":
            total, history = 0, []
            events.append({"frame_id": f["frame_id"], "denom_id": None,
                           "action": "reset", "running_total": 0})
            say("Total reset.")

    return {"total": total, "spoken": spoken, "events": events, "predictions": predictions}


# ---------------------------------------------------------------- database
def build_database(clean, sessions, results, db_path=DB_PATH):
    if os.path.exists(db_path):
        os.remove(db_path)
    con = sqlite3.connect(db_path)
    with open("schema.sql") as f:
        con.executescript(f.read())
    con.executemany("INSERT INTO denominations VALUES (?,?,?,?)",
                    [(v, f"{v} denars", lo, hi) for v, lo, hi in DENOMINATIONS])
    con.executemany("INSERT INTO sessions VALUES (?,?,?,?)",
                    [(s["session_id"], s["scenario"], int(s["expected_total"]), s["created_at"])
                     for s in sessions])
    con.executemany("INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(r["frame_id"], r["session_id"], r["seq"], r["brightness"], r["blur_var"],
                      r["mean_hue"], r["saturation"], r["true_label"], r["side"], r["gesture"])
                     for r in clean])
    for sid, res in results.items():
        con.executemany("INSERT INTO scan_events (session_id, frame_id, denom_id, action, running_total) "
                        "VALUES (?,?,?,?,?)",
                        [(sid, e["frame_id"], e["denom_id"], e["action"], e["running_total"])
                         for e in res["events"]])
    con.commit()
    con.close()


def load_sessions(path=os.path.join(DATA_DIR, "sessions.csv")):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_all():
    raw = load_frames()
    clean, report = preprocess(raw)
    sessions = load_sessions()
    results = {}
    for s in sessions:
        sid = s["session_id"]
        results[sid] = run_session([r for r in clean if r["session_id"] == sid])
    return raw, clean, report, sessions, results


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    raw, clean, report, sessions, results = run_all()
    build_database(clean, sessions, results)

    print("VoxCash non-AI baseline")
    print("=" * 60)
    print(f"Preprocessing: {report['input_rows']} rows in, {report['duplicates_removed']} duplicates removed, "
          f"{report['rows_with_missing_values']} rows with missing values, {report['clean_rows']} clean rows")
    print()
    for s in sessions:
        sid = s["session_id"]
        if only and sid != only:
            continue
        res = results[sid]
        exp = int(s["expected_total"])
        ok = "MATCH" if res["total"] == exp else "MISMATCH"
        print(f"[{sid}] {s['scenario']}")
        for msg in res["spoken"]:
            print(f"   says: \"{msg}\"")
        print(f"   final total: {res['total']}   expected by hand: {exp}   -> {ok}")
        print()
    print(f"Database written to {DB_PATH}")


if __name__ == "__main__":
    main()
