# type: ignore
# ruff: noqa: E501
"""Tables of ``review4_prestatement.md`` into ``results/review4/*.csv`` from the latest clean runs of ``review4_pv`` (B1) and ``review4_wind`` (B2).
B1: recall per (fleet, seed, method, step length); drop = outage-only control recall minus masked recall, t interval over the 40 fleet-seed runs.
B2: unit x calendar-month paired bootstrap (2000 draws) as ``review3_summarise.ratio_pair``. Run: ``uv run python experiments/review4_summarise.py``.
"""

import importlib.util
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review4" + SUF)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r3 = _load("review3_summarise")
ds = r3.ds
rs = r3.rs
METHODS = ["dec", "comb", "reflash", "dur", "lel1", "ali"]


def b1() -> None:
    res = rs.latest("review4_pv") if hasattr(rs, "latest") else ds.latest("review4_pv")
    h = pd.DataFrame(res["hits"])
    rec = h.groupby(["fleet", "seed", "method", "arm", "length"])["hit"].mean().reset_index()
    rec.to_csv(OUT / "B1_recall_per_run.csv", index=False)
    ctl = rec[rec["arm"] == "control"].set_index(["fleet", "seed", "method"])["hit"]
    rows = []
    for m in METHODS:
        c = ctl.xs(m, level="method")
        for L in (20, 40, 60, 90, 0):
            r = rec[(rec["arm"] == "masked") & (rec["method"] == m) & (rec["length"] == L)].set_index(
                ["fleet", "seed"]
            )["hit"]
            d = (c.reindex(r.index) - r).to_numpy()
            mean, lo, hi = ds.tint(d)
            blo, bhi = ds.boot_pairs(d)
            rows.append({"method": m, "length_days": "to end of year" if L == 0 else L, "n_runs": len(d),
                         "masked_recall": float(r.mean()), "control_recall": float(c.reindex(r.index).mean()),
                         "drop": mean, "t_lo": lo, "t_hi": hi, "boot_lo": blo, "boot_hi": bhi})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "B1_recall_drop.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "B1_provenance.csv", index=False)


def b2() -> None:
    res = rs.latest("review4_wind" + SUF) if hasattr(rs, "latest") else ds.latest("review4_wind" + SUF)
    fl = {f["fleet"]: f for f in res["fleets"]}
    lags = sorted(int(k[1:]) for k in next(iter(fl.values()))["lost_after"])
    used = [
        f
        for f in fl
        if all(
            rs.row_of(fl[f], *k).get("ok") is not False
            for k in (("ours_1d", "matched:rule_xy"), ("ours_3d", "matched:rule_xy"))
        )
    ]
    rows = []
    for R in lags:
        flR = {f: {**v, "lost_after": v["lost_after"][f"R{R}"]} for f, v in fl.items()}
        for scope in (*fl, "pooled"):
            sl = used if scope == "pooled" else ([scope] if scope in used else [])
            if not sl:
                continue
            for lab, a, b in (
                ("ours 1 d vs duration rule", ("ours_1d", "matched:rule_xy"), ("rule_xy", "published")),
                ("ours 1 d vs ours 3 d", ("ours_1d", "matched:rule_xy"), ("ours_3d", "matched:rule_xy")),
            ):
                rows.append({"lag_days": R, "scope": scope, "pair": lab, "a": a[0], "b": b[0], "fleets_used": ",".join(sl),
                             **r3.ratio_pair(flR, sl, a, b, "lost_after")})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "B2_recoverable_by_lag.csv", index=False)
    pd.DataFrame([{"run": res["_run"], "commit": res["_commit"]}]).to_csv(OUT / "B2_provenance.csv", index=False)


if __name__ == "__main__":
    import sys

    OUT.mkdir(parents=True, exist_ok=True)
    for w in sys.argv[1:] or ["b1", "b2"]:
        {"b1": b1, "b2": b2}[w]()
