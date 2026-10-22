"""Aggregate cached per-event evaluations with EnergyFaultDetector's official ``CAREScore`` (final score, sub-scores).

One-off script for the EnergyFaultDetector interpreter (commit 43ee4a2), launched by ``experiments/care_repro.py``.
Input: the per-event JSON records written by ``scripts/care_efd_run.py``
(``<runs>/<method>/seed<k>/<farm>/<event>.json``, each the return value of the package's
``CAREScore.evaluate_event``). Output (stdout, JSON): per method and seed the package's ``get_final_score``,
``calculate_avg_coverage / _avg_earliness / calculate_reliability / _avg_accuracy`` for all events and for each farm,
the numbers of detected anomaly events and of normal events with an alarm, and every per-event record.
Run: ``<efd python> -I scripts/care_efd_score.py --runs <dir>``.
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from energy_fault_detector.evaluation import CAREScore

FARMS = ("A", "B", "C")


def _clean(rec: dict) -> dict:
    out = dict(rec)
    for key in ("weighted_score", "f_beta_score", "early_detection_time"):
        if out.get(key) is None:
            out[key] = float("nan")
    out["first_time_detected"] = float("nan")  # only used for a column of the package's own table
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)
    out: dict[str, dict] = {}
    for method_dir in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        method = method_dir.name
        for seed_dir in sorted(method_dir.glob("seed*")):
            seed = int(seed_dir.name.removeprefix("seed"))
            records = []
            for farm in FARMS:
                for path in sorted((seed_dir / farm).glob("*.json")):
                    records.append(json.loads(path.read_text()))
            if not records:
                continue
            scorer = CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
            scorer._evaluated_events = [_clean(r) for r in records]
            table = scorer.evaluated_events
            entry: dict = {"n_events": len(records), "records": records}
            farm_ids = {f: [r["event_id"] for r in records if r["farm"] == f] for f in FARMS}
            for name, ids in {"all": None, **farm_ids}.items():
                sel = table if ids is None else table[table["event_id"].isin(ids)]
                if sel["event_label"].nunique() < 2:
                    entry[name] = None
                    continue
                anom = sel["event_label"] == "anomaly"
                entry[name] = {
                    "score": float(scorer.get_final_score(event_selection=ids)),
                    "coverage": float(scorer.calculate_avg_coverage(ids)),
                    "earliness": float(scorer.calculate_avg_earliness(ids)),
                    "reliability": float(scorer.calculate_reliability(ids)),
                    "accuracy": float(scorer.calculate_avg_accuracy(ids)),
                    "n_anomaly": int(anom.sum()),
                    "n_normal": int((~anom).sum()),
                    "n_detected_anomaly": int(sel.loc[anom, "anomaly_detected"].sum()),
                    "n_detected_normal": int(sel.loc[~anom, "anomaly_detected"].sum()),
                }
            out.setdefault(method, {})[str(seed)] = entry
    print(json.dumps(out, default=lambda o: None if pd.isna(o) else str(o)))


if __name__ == "__main__":
    main()
