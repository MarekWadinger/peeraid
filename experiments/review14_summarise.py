# type: ignore
# ruff: noqa: E501
"""Table of H8 of ``review14_prestatement.md`` into ``results/review14/H8_attribution.csv`` from the latest clean run of ``review14``.
Per farm and pooled, per arm: exempt false openings, class counts and shares, partial-loss share (c_derating_or_curtailment + g_unexplained), and the same with the
protected baseline of the original diagnosis (``cls_protected_b``). Run: ``uv run python experiments/review14_summarise.py``."""

import importlib.util
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review14" + SUF)
WIND = ("hot", "penmanshiel", "kelmarsh")
PARTIAL = ("c_derating_or_curtailment", "g_unexplained")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    rs = _load("review_summarise")
    classes = _load("hot_false_outages").CLASSES
    res = rs.latest("review14" + SUF)
    ops = pd.DataFrame([{**o, "fleet": f["fleet"]} for f in res["fleets"] for o in f["openings"]])
    rows = []
    for scope in (*WIND, "pooled"):
        sub = ops if scope == "pooled" else ops[ops["fleet"] == scope]
        for arm in ("ours_1d", "ours_3d"):
            a = sub[sub["arm"] == arm]
            n = len(a)
            r = {"scope": scope, "arm": arm, "n_exempt_false": n}
            if scope != "pooled":
                f = next(f for f in res["fleets"] if f["fleet"] == scope)
                r |= {
                    "cut": f["cuts"][arm],
                    "target_false_exempt": f["target_false_exempt"],
                    "per_turbine_year": n / f["unit_years"],
                }
            for k in classes:
                r[f"n_{k}"] = int((a["cls"] == k).sum())
                r[f"share_{k}"] = float((a["cls"] == k).mean()) if n else float("nan")
            r["partial_loss_n"] = int(a["cls"].isin(PARTIAL).sum())
            r["partial_loss_share"] = float(a["cls"].isin(PARTIAL).mean()) if n else float("nan")
            r["partial_loss_share_protected_b"] = (
                float(a["cls_protected_b"].isin(PARTIAL).mean()) if n else float("nan")
            )
            rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(run=res["_run"], commit=res["_commit"]).to_csv(OUT / "H8_attribution.csv", index=False)


if __name__ == "__main__":
    main()
