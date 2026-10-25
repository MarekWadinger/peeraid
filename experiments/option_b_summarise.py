# type: ignore
"""Aggregate the option-B grid into ``results/option_b_grid/summary.csv`` and print the tuning decision.

Rule fixed in ``option_b_prestatement.md``: maximise pooled recall subject to false outage alarms per turbine-year
<= 3.3 on every fleet; ties (3 decimals): largest q, then smallest m.
Run: ``uv run python experiments/option_b_summarise.py``.
"""

import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAP = 3.3


def _latest(name: str) -> dict:
    d = sorted((ROOT / "results" / name).glob("2*"))[-1]
    f = d / "result.json"
    if f.exists():
        return json.loads(f.read_text())
    with gzip.open(d / "result.json.gz") as fh:
        return json.loads(fh.read())


def main() -> None:
    r = _latest("option_b_grid")
    df = pd.DataFrame(r.get("result", r)["points"])
    g = df.groupby(["variant", "q", "m"], dropna=False)
    rows = []
    for (v, q, m), x in g:
        row = {"variant": v, "q": q, "m": m, "pooled_recall": x["n_detected"].sum() / x["n_episodes"].sum()}
        for _, p in x.iterrows():
            row[f"false_py_{p['fleet']}"] = p["false_per_unit_year"]
            row[f"false_n_{p['fleet']}"] = p["n_false_exempt"]
            row[f"reopen7_{p['fleet']}"] = p["n_false_exempt_reopen7"] / max(p["n_false_exempt"], 1)
            row[f"gated_days_{p['fleet']}"] = p["n_gated_unit_days"]
        rows.append(row)
    out = pd.DataFrame(rows)
    fl = [c for c in out if c.startswith("false_py_")]
    out["feasible"] = (out[fl] <= CAP).all(axis=1)
    out.to_csv(ROOT / "results" / "option_b_grid" / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    grid = out[out["variant"].str.startswith("B_") & out["feasible"]].copy()
    if grid.empty:
        print("NO FEASIBLE GRID POINT")
        return
    grid["rec3"] = grid["pooled_recall"].round(3)
    best = grid.sort_values(["rec3", "q", "m"], ascending=[False, False, True]).iloc[0]
    print("BEST", best["variant"], best["q"], best["m"], best["pooled_recall"])


if __name__ == "__main__":
    main()
