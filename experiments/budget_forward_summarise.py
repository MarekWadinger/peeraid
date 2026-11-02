# type: ignore
# ruff: noqa: E501
"""Tables of ``budget_forward_prestatement.md`` into ``results/budget_forward/*.csv`` from the latest clean run.
Run: ``uv run python experiments/budget_forward_summarise.py``."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "budget_forward"
BAND = (0.8, 1.25)


def latest() -> tuple[str, dict]:
    for d in sorted((p for p in OUT.iterdir() if p.is_dir()), reverse=True):
        if not json.loads((d / "meta.json").read_text())["git_dirty"]:
            return d.name, json.loads(gzip.open(d / "result.json.gz", "rt").read())
    raise SystemExit("no clean run")


def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(keys, sort=False):
        r = g["ratio"]
        rec = g["n_det"].sum() / g["n_eps"].sum() if g["n_eps"].sum() else np.nan
        rows.append((k if isinstance(k, tuple) else (k,)) + (
            len(g), r.median(), r.min(), r.max(), ((r >= BAND[0]) & (r <= BAND[1])).mean(), (r > BAND[1]).mean(), (r < BAND[0]).mean(),
            g["poisson_in_band"].mean() if "poisson_in_band" in g else np.nan, rec, int(g["n_eps"].sum())))  # fmt: skip
    return pd.DataFrame(
        rows,
        columns=keys
        + [
            "n_farm_years",
            "median_ratio",
            "min_ratio",
            "max_ratio",
            "share_in_band",
            "share_above",
            "share_below",
            "poisson_share_in_band",
            "recall_pooled",
            "n_stops",
        ],
    )


def main() -> None:
    run_id, res = latest()
    fy = pd.DataFrame(res["farm_years"])
    fx = pd.DataFrame(res["fixed"])
    fy.to_csv(OUT / "farm_years.csv", index=False)
    fx.to_csv(OUT / "fixed_cut.csv", index=False)
    pd.DataFrame(res["years"]).to_csv(OUT / "years.csv", index=False)
    s = summarise(fy, ["variant", "kind", "rate"])
    s.to_csv(OUT / "summary.csv", index=False)
    sf = summarise(fx.assign(poisson_in_band=np.nan), ["kind", "rate"])
    sf.to_csv(OUT / "summary_fixed.csv", index=False)
    sp = summarise(fy, ["variant", "kind", "rate", "farm"])
    sp.to_csv(OUT / "summary_by_farm.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(run_id)
    print(s.round(3).to_string())
    print(sf.round(3).to_string())
    print(sp.round(3).to_string())


if __name__ == "__main__":
    main()
