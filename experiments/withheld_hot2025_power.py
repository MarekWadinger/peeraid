# ruff: noqa: E501
"""Indicative power of the withheld run, from SEEN data only (Hill of Towie 2017-2024, option A).

For each calendar year of the seen Hill of Towie test period, take that year's labelled episodes from the stored option A
run (``types_wind_opta``, outage type matched to the competitor's false-alarm count over the whole 2017-2024 period, not
per year) and the stored competitor run (``v6_wind_hot``), and compute the same paired unit x month bootstrap interval of
recall(ours) - recall(competitor) that the withheld run will use. It shows how wide the interval is at 11-36 episodes
and in how many seen years the P2 / P4 criterion (lower bound > 0) would have held. Indicative only: the matching is
not redone per year. Writes ``results/withheld_hot2025_power/summary.csv``.
Run: ``uv run python experiments/withheld_hot2025_power.py``.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
OPTA = "types_wind_opta/20261025T150001Z-9e4e225"
V6 = "v6_wind_hot/20261023T083531Z-1516806"


def load(run: str) -> dict:
    d = ROOT / "results" / run
    gz = d / "result.json.gz"
    return json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())


def main() -> None:
    tw, v6 = load(OPTA), load(V6)
    hot = next(f for f in tw["fleets"] if f["fleet"] == "hot")
    months, units = hot["months"], hot["units"]
    myr = np.array([int(x[:4]) for x in months])
    rows = []
    for comp in ("rule_xy", "peers_leloux", "v2021"):
        m = next(r for r in hot["matched"] if r["mode"] == f"matched:{comp}")
        c = next(r for r in v6["rows"] if r["method"] == comp and r["mode"] == "published")
        a, b = np.array(m["episodes"]["det"], float), np.array(c["episodes"]["det"], float)
        u, mi = np.array(m["episodes"]["u"]).astype(int), np.array(m["episodes"]["m"]).astype(int)
        yr = myr[mi]
        for y in sorted(set(yr)):
            sel = yr == y
            mm = np.flatnonzero(myr == y)
            pos = {k: i for i, k in enumerate(mm)}
            mon = np.array([pos[k] for k in mi[sel]])
            uc = stratified_counts(np.zeros(len(units), dtype=int), 2000, seed=0)
            mc = stratified_counts(np.zeros(len(mm), dtype=int), 2000, seed=1)
            d = two_way_ratio(np.column_stack([a[sel], b[sel]]), np.ones(sel.sum()), u[sel], mon, uc, mc)
            lo, hi = percentile_interval(d[:, 0] - d[:, 1])
            rows.append({"competitor": comp, "matchable_over_8_years": m["ok"], "year": int(y), "n_episodes": int(sel.sum()),
                         "diff": a[sel].mean() - b[sel].mean(), "ci_lo": lo, "ci_hi": hi, "half_width": (hi - lo) / 2})  # fmt: skip
    t = pd.DataFrame(rows)
    out = ROOT / "results" / "withheld_hot2025_power"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "summary.csv", index=False)
    print(f"sources: {OPTA}, {V6}")
    print(t.round(3).to_string(index=False))
    g = t.groupby("competitor")
    print(pd.DataFrame({"years_lower_gt_0": g["ci_lo"].apply(lambda s: int((s > 0).sum())), "years": g.size(),
                        "median_half_width": g["half_width"].median(),
                        "min_n": g["n_episodes"].min(), "max_n": g["n_episodes"].max()}).round(3))  # fmt: skip


if __name__ == "__main__":
    main()
