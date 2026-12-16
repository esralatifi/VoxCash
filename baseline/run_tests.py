"""
VoxCash Week 2: test runner.

Runs every test case against the baseline, compares the expected result
(worked out by hand before running) with the actual result, and writes
Week2_Test_Log.csv.

Run:  python run_tests.py
"""
import csv
from datetime import datetime

from baseline import run_all, run_session, classify_frame

raw, clean, report, sessions, results = run_all()
expected_totals = {s["session_id"]: int(s["expected_total"]) for s in sessions}


def adds(sid):
    return [e["denom_id"] for e in results[sid]["events"] if e["action"] == "add"]


def said(sid, text):
    return any(text in m for m in results[sid]["spoken"])


tests = []


def case(tc_id, category, description, input_desc, expected, actual_fn):
    try:
        actual = actual_fn()
    except Exception as exc:  # a crash is recorded as a failure, not hidden
        actual = f"CRASH: {exc}"
    tests.append({
        "test_id": tc_id, "category": category, "description": description,
        "input": input_desc, "expected_result": str(expected), "actual_result": str(actual),
        "status": "PASS" if str(actual) == str(expected) else "FAIL",
    })


# ---- normal cases
case("TC01", "Normal", "Three bills scanned one after another, bill removed in between",
     "S01: 500, 100, 1000 (8 frames each), tap at the end",
     "adds=[500, 100, 1000], total=1600",
     lambda: f"adds={adds('S01')}, total={results['S01']['total']}")
case("TC02", "Normal", "Every denomination recognized once with the right value",
     "S02: 10, 50, 100, 200, 500, 1000, 2000",
     "adds=[10, 50, 100, 200, 500, 1000, 2000], total=3860",
     lambda: f"adds={adds('S02')}, total={results['S02']['total']}")

# ---- missing or zero data
case("TC03", "Missing data", "Frames with blank sensor values are skipped without crashing",
     "S04: 3 frames with blank blur_var and mean_hue",
     "rows_with_missing=3, total=100",
     lambda: f"rows_with_missing={report['rows_with_missing_values']}, total={results['S04']['total']}")
case("TC04", "Zero data", "Covered lens (brightness 0) gives light guidance, not a bill",
     "S04: 4 frames with brightness = 0",
     "says 'I need more light.'=True, counted bills before the 100=0",
     lambda: f"says 'I need more light.'={said('S04', 'I need more light.')}, "
             f"counted bills before the 100={len(adds('S04')) - 1}")
case("TC05", "Zero data", "Session with zero frames returns total 0 and a clear message",
     "S05: empty session",
     "total=0, message='No camera frames received. I don't see a bill.'",
     lambda: f"total={results['S05']['total']}, message='{results['S05']['spoken'][0]}'")

# ---- duplicates
case("TC06", "Duplicate data", "Duplicate rows in the file are removed during preprocessing",
     "S03: last 7 rows of the 50 bill copied again in the CSV",
     "duplicates_removed=7",
     lambda: f"duplicates_removed={report['duplicates_removed']}")
case("TC07", "Duplicate data", "One bill held still for 40 frames is counted only once",
     "S03: 200 front on 40 consecutive frames, then a 50",
     "adds=[200, 50], total=250",
     lambda: f"adds={adds('S03')}, total={results['S03']['total']}")

# ---- edge cases
case("TC08", "Edge case", "Flipping a bill front to back while in view does not count it twice",
     "S06: 500 front (6 frames) then 500 back (6 frames), no gap",
     "500 added 1 time",
     lambda: f"500 added {adds('S06').count(500)} time" + ("s" if adds('S06').count(500) != 1 else ""))
case("TC09", "Edge case", "Undo removes the last bill only",
     "S06: 500, 2000, double tap, 1000",
     "total=1500",
     lambda: f"total={results['S06']['total']}")
case("TC10", "Edge case", "Bill seen for fewer than 5 frames is not counted",
     "S07: 200 visible for only 3 frames",
     "200 counted=False, total=100",
     lambda: f"200 counted={200 in adds('S07')}, total={results['S07']['total']}")
case("TC11", "Edge case", "Dark and blurry frames give the right spoken guidance",
     "S07: 4 dark frames, then 4 blurry frames",
     "light message=True, steady message=True",
     lambda: f"light message={said('S07', 'I need more light.')}, steady message={said('S07', 'Hold the bill steady.')}")
case("TC12", "Edge case", "Undo with nothing scanned does not make the total negative",
     "S08: double tap before any bill, then 50, then long press",
     "says 'Nothing to undo'=True, final total=0",
     lambda: f"says 'Nothing to undo'={said('S08', 'Nothing to undo')}, final total={results['S08']['total']}")

# ---- overall check against hand totals
case("TC13", "Overall", "Every session total matches the total calculated by hand",
     "All 8 sessions",
     "8/8 sessions match",
     lambda: f"{sum(results[s]['total'] == t for s, t in expected_totals.items())}/{len(expected_totals)} sessions match")


def frame_accuracy():
    """Frame-level check: for clean, well lit, sharp bill frames the rule should
    return the true denomination."""
    good = [r for r in clean if r["true_label"] != "no_bill" and not r["has_missing"]
            and r["brightness"] >= 40 and r["blur_var"] >= 100]
    correct = sum(classify_frame(r) == r["true_label"] for r in good)
    return correct, len(good)


case("TC14", "Overall", "Rule-based classifier on clear bill frames",
     "All clean, well lit, sharp bill frames",
     "accuracy=100.0%",
     lambda: "accuracy={:.1f}%".format(100 * frame_accuracy()[0] / frame_accuracy()[1]))

if __name__ == "__main__":
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    for t in tests:
        t["run_at"] = run_time
    fields = ["test_id", "category", "description", "input", "expected_result",
              "actual_result", "status", "run_at"]
    with open("Week2_Test_Log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(tests)
    passed = sum(t["status"] == "PASS" for t in tests)
    for t in tests:
        print(f"{t['test_id']}  {t['status']}  {t['description']}")
        if t["status"] == "FAIL":
            print(f"      expected: {t['expected_result']}")
            print(f"      actual:   {t['actual_result']}")
    print(f"\n{passed}/{len(tests)} tests passed. Log written to Week2_Test_Log.csv")
