"""Tally M1b (post hoc, round-6 review): among stops with at most two deficit days, those with a removed stop day.

Reads the per-fault output of the stored round-5 run (``results/round5_dev/<run>/result.json``; fields ``days``,
``n_valid_days``, ``n_def_c3``, ``det_1d``, ``det_3d``) and writes ``results/review/M1b_gate_tally.csv`` (per group, the
number of faults and the recall of the one-day alarm and the three-day variant, both matched to the duration rule's
exempt false-alarm count) and ``M1b_matched_cuts.csv`` (the two matched cuts per farm). A stop day is
"removed" when it is not valid (low-energy gate, invalid peer median, missing data or a baseline not yet enabled).
Run from the repository root: ``uv run python scripts/round5_gate_tally.py``.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = sorted((ROOT / "results" / "round5_dev").glob("*/result.json"))[-1]
OUT = ROOT / "results" / "review" / "M1b_gate_tally.csv"
CUTS = ROOT / "results" / "review" / "M1b_matched_cuts.csv"


def main() -> None:
    faults = [f for fleet in json.loads(RUN.read_text())["fleets"] for f in fleet["faults"]]
    groups = {
        "all": faults,
        "deficit_days_le2": [f for f in faults if f["n_def_c3"] <= 2],
        "deficit_days_le2_with_removed_day": [
            f for f in faults if f["n_def_c3"] <= 2 and f["n_valid_days"] < f["days"]
        ],
        "deficit_days_le2_no_removed_day": [f for f in faults if f["n_def_c3"] <= 2 and f["n_valid_days"] == f["days"]],
        "no_valid_day_in_stop": [f for f in faults if f["n_valid_days"] == 0],
        "deficit_days_ge3_with_removed_day": [
            f for f in faults if f["n_def_c3"] >= 3 and f["n_valid_days"] < f["days"]
        ],
    }
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n_faults", "recall_1d", "recall_3d", "source"])
        for name, g in groups.items():
            n = len(g)
            w.writerow([name, n, sum(f["det_1d"] for f in g) / n, sum(f["det_3d"] for f in g) / n, RUN.parent.name])
    assert len(groups["deficit_days_le2"]) == 169  # M1 bins 0-1 and 2: 60 + 109
    with CUTS.open("w", newline="") as fh:  # the matched cuts behind the deficit-day count, per farm
        w = csv.writer(fh)
        w.writerow(["fleet", "cut_1d", "cut_3d", "ratio", "source"])
        for fleet in json.loads(RUN.read_text())["fleets"]:
            c1, c3 = fleet["cut_1d"], fleet["cut_3d"]
            w.writerow([fleet["fleet"], c1, c3, c1 / c3, RUN.parent.name])


if __name__ == "__main__":
    main()
