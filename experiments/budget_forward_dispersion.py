"""Post hoc, on the stored ``budget_forward`` run: Pearson dispersion of the yearly alarm counts at the stated cut
0.5, per farm (1 = Poisson). Expected count per year = the farm's mean rate x that year's turbine-years. Writes
``results/budget_forward/dispersion.csv``."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "budget_forward" / "20261102T093410Z-3e55c66"

if __name__ == "__main__":
    with gzip.open(RUN / "result.json.gz", "rt") as fh:
        res = json.load(fh)
    grid, years = pd.DataFrame(res["grid"]), pd.DataFrame(res["years"])
    cut = grid["cut"].unique()[np.argmin(np.abs(grid["cut"].unique() - 0.5))]
    d = grid[grid["cut"] == cut].merge(years, on=["farm", "year"])
    d = d[d["kept"]]
    rows = []
    for col in ("n_open", "n_false_ex"):
        for farm, x in d.groupby("farm"):
            mu = x[col].sum() / x["unit_years"].sum() * x["unit_years"]
            disp = float(((x[col] - mu) ** 2 / mu).sum() / (len(x) - 1))
            rows.append({"count": col, "farm": farm, "years": len(x), "mean": float(x[col].mean()), "dispersion": disp})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "budget_forward" / "dispersion.csv", index=False)
    print(out.round(2).to_string(index=False))
