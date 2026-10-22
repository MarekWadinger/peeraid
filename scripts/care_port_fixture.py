"""Write ``tests/fixtures/care_score_fixture.json``: official ``CAREScore`` outputs on synthetic events.

One-off script for the EnergyFaultDetector interpreter (commit 43ee4a2; see ``scripts/care_efd_run.py``). The fixture
lets ``tests/test_care.py`` check ``anomalydetection.care`` against the package without importing it.
Run: ``<efd python> -I scripts/care_port_fixture.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from energy_fault_detector.evaluation import CAREScore

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "care_score_fixture.json"


def main() -> None:
    rng = np.random.default_rng(7)
    groups = {"main": (0.02, 0.3), "no_detection": (0.0, 0.0), "accuracy_below_half": (1.2, 0.9)}
    out_groups = {}
    for name, (normal_rate, _) in groups.items():
        scorer = CAREScore()
        cases = []
        for k in range(14):
            n = int(rng.integers(150, 400))
            time = pd.date_range("2022-03-01", periods=n, freq="10min")
            label = "anomaly" if k % 2 == 0 else "normal"
            start = int(rng.integers(0, n // 2))
            end = int(rng.integers(start + n // 4, n))
            normal = rng.random(n) > (0.15 if k % 3 else 0.0)
            if label == "normal":
                pred = rng.random(n) < normal_rate * [0.5, 1.0, 1.5, 0.2][k % 4]
            else:
                pred = rng.random(n) < ([0.3, 0.6, 0.9, 1.0][k % 4] if name != "no_detection" else 0.0)
                if name == "main" and k % 4 == 3:
                    pred[start:end] = True
            ignore = k % 5 == 0
            ev = scorer.evaluate_event(
                event_id=k, event_start=time[start], event_end=time[end], event_label=label,
                predicted_anomalies=pd.Series(pred, index=time), normal_index=pd.Series(normal, index=time),
                ignore_normal_index=ignore,
            )  # fmt: skip
            keys = ("weighted_score", "max_criticality", "f_beta_score", "accuracy", "tp", "fp", "tn", "fn")
            cases.append(
                {
                    "time": [str(t) for t in time], "pred": pred.tolist(), "normal": normal.tolist(),
                    "event_start": str(time[start]), "event_end": str(time[end]), "label": label, "event_id": k,
                    "ignore_normal_index": ignore,
                    "expected": {key: (None if isinstance(v, float) and np.isnan(v) else float(v))
                                 for key, v in ev.items() if key in keys},
                }
            )  # fmt: skip
        final = {
            "score": float(scorer.get_final_score()),
            "coverage": float(scorer.calculate_avg_coverage()),
            "earliness": float(scorer.calculate_avg_earliness()),
            "reliability": float(scorer.calculate_reliability()),
            "accuracy": float(scorer.calculate_avg_accuracy()),
        }
        out_groups[name] = {"cases": cases, "final": final}
        print(name, final)
    OUT.write_text(json.dumps({"commit": "43ee4a2b230815b832bf69f9656f7d421cb22466", "groups": out_groups}) + "\n")


if __name__ == "__main__":
    main()
