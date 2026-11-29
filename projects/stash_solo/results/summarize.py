"""Summarise stash_headless CSVs: one row per run, then per-condition medians."""
import csv
import glob
import os
import statistics
import sys

folder = sys.argv[1]
rows = []

for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
    name = os.path.basename(path)[:-4]
    condition, seed = name.rsplit("_s", 1)
    train = []
    test = {}
    test_steps = None
    in_test = False

    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("test at busy"):
                in_test = True
                test_steps = float(line.split("(")[1].split()[0])
                continue
            parts = line.split(",")
            if in_test:
                if parts[0] in ("normal", "wiped", "transplanted"):
                    test[parts[0]] = [float(x) for x in parts[1:]]
            elif parts[0] != "hours":
                train.append([float(x) for x in parts])

    if not train:
        continue

    first_pass = next((r[0] for r in train if r[3] > 0), None)
    passed_window = next((r[0] for r in train if r[3] > 32), None)
    last = train[-1]
    late = train[len(train) * 3 // 4:]

    rows.append({
        "condition": condition,
        "seed": seed,
        "hours": last[0],
        "best": int(last[3]),
        "first_pass_h": first_pass,
        "past_window_h": passed_window,
        "late_found": statistics.mean(r[4] for r in late),
        "late_readout": statistics.mean(r[7] for r in late),
        "test_steps": test_steps,
        "found": test.get("normal", [0, None])[1],
        "wiped": test.get("wiped", [0, None])[1],
        "nearer_donor": test.get("transplanted", [0] * 6)[5] if test else None,
        "found_donor": test.get("transplanted", [0] * 6)[3] if test else None,
    })


def fmt(value, pct=False):
    if value is None:
        return "-"
    if pct:
        return f"{100 * value:.0f}%"
    if isinstance(value, float):
        return f"{value:.0f}" if value >= 10 else f"{value:.2f}"
    return str(value)


print("condition | seed | hours | best | first pass h | past 32 h | late found | late readout | test steps | found | wiped | nearer donor | found donor")
for r in rows:
    print(" | ".join([
        r["condition"], r["seed"], fmt(r["hours"]), str(r["best"]), fmt(r["first_pass_h"]), fmt(r["past_window_h"]),
        fmt(r["late_found"], True), fmt(r["late_readout"]), fmt(r["test_steps"]), fmt(r["found"], True),
        fmt(r["wiped"], True), fmt(r["nearer_donor"], True), fmt(r["found_donor"], True),
    ]))
