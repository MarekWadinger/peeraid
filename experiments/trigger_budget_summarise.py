# ruff: noqa: E501
"""Tables of the trigger-by-budget analysis (``trigger_budget_prestatement.md``) into ``results/trigger_budget/``.

``curves.csv``: both curves and the competitor points, per scope (hot, penmanshiel, kelmarsh, pooled). ``summary.csv``:
crossover and recall at fixed budgets (linear interpolation in log10 false rate). Reads the latest clean runs of
``trigger_budget``, ``review_wind`` (competitors at published settings) and ``review_wind_k``. Run:
``uv run python experiments/trigger_budget_summarise.py``. EXPLORATORY.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "trigger_budget"
WIND = ("hot", "penmanshiel", "kelmarsh")
SCOPES = (*WIND, "pooled")
BUDGETS = (0.04, 0.5, 1.0, 2.16, 3.3)
PUBLISHED = {"rule_xy": "rule_xy (3-day)", "peers_leloux": "peers_leloux (3-day)", "leloux_pub": "leloux_pub (1-day)", "v2021": "v2021",
             "papatheou_evs": "papatheou_evs", "cambron_ewma": "cambron_ewma", "skomedal_pub": "skomedal_pub"}  # fmt: skip


def latest(name: str, run: str | None = None) -> dict:
    for d in reversed(sorted(p for p in (ROOT / "results" / name).glob("*") if p.is_dir())):
        meta = json.loads((d / "meta.json").read_text())
        if meta["git_dirty"]:
            continue
        gz = d / "result.json.gz"
        res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
        res["_run"] = f"{name}/{d.name}"
        return res
    raise FileNotFoundError(name)


def point(fleets: dict, rows: dict) -> dict:
    """Pooled / per-fleet point from a dict fleet -> row."""
    out = {}
    for scope in SCOPES:
        fl = WIND if scope == "pooled" else (scope,)
        ms = [rows[f]["metrics"] for f in fl]
        nf = sum(m["n_false_exempt"] for m in ms)
        uy = sum(m["unit_years"] for m in ms)
        nd = sum(m["n_detected"] for m in ms)
        ne = sum(m["n_episodes"] for m in ms)
        no = sum(m["n_open"] for m in ms)
        nfr = sum(m["n_false"] for m in ms)
        out[scope] = {"false_per_turbine_year": nf / uy, "recall": nd / ne, "precision": 1 - nfr / no if no else np.nan,
                      "n_false_exempt": nf, "n_faults": ne, "n_detected": nd, "unit_years": uy}  # fmt: skip
    return out


def interp(curve: pd.DataFrame, f: float) -> float:
    c = curve[curve["false_per_turbine_year"] > 0].groupby("false_per_turbine_year", as_index=False)["recall"].max()
    c = c.sort_values("false_per_turbine_year")
    x = np.log10(c["false_per_turbine_year"].to_numpy())
    if not (x.min() <= np.log10(f) <= x.max()):
        return np.nan
    return float(np.interp(np.log10(f), x, c["recall"].to_numpy()))


def main() -> None:
    tb = latest("trigger_budget")
    rw = latest("review_wind")
    rk = latest("review_wind_k")
    wf = {f["fleet"]: f for f in tb["fleets"]}
    rows = []
    for k in (1, 3):
        for d in tb["curve_grid"]:
            pts = point(
                wf, {f: next(r for r in wf[f]["rows"] if r["method"] == f"ours_{k}d" and r["knob"] == d) for f in WIND}
            )
            for s, p in pts.items():
                rows.append({"kind": "curve", "method": f"ours_{k}d", "d_big": d, "scope": s, **p})
    # competitors at published settings
    for _src, res in (("review_wind", rw), ("review_wind_k", rk)):
        rf = {f["fleet"]: f for f in res["fleets"]}
        for m in PUBLISHED:
            try:
                rr = {f: next(r for r in rf[f]["rows"] if r["method"] == m and r["mode"] == "published") for f in WIND}
            except StopIteration:
                continue
            for s, p in point(rf, rr).items():
                rows.append(
                    {"kind": "competitor", "method": m, "d_big": np.nan, "scope": s, "source_run": res["_run"], **p}
                )
    curves = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    curves.assign(curve_run=tb["_run"]).to_csv(OUT / "curves.csv", index=False)

    # check: the 1-day curve reproduces results/review/I_operating_curve.csv
    ref = pd.read_csv(ROOT / "results" / "review" / "I_operating_curve.csv")
    mine = curves[(curves.method == "ours_1d") & (curves.scope == "pooled")].sort_values("d_big")
    n_match = int(np.isclose(mine["recall"].to_numpy(), ref.sort_values("d_big")["pooled_recall"].to_numpy()).all())
    assert n_match == 1, "1-day curve differs from I_operating_curve.csv"

    summ = []
    for s in SCOPES:
        c1 = curves[(curves.method == "ours_1d") & (curves.scope == s)]
        c3 = curves[(curves.method == "ours_3d") & (curves.scope == s)]
        c1, c3 = (
            c1[c1["false_per_turbine_year"] > 0],
            c3[c3["false_per_turbine_year"] > 0],
        )  # log axis: zero-rate points stay in curves.csv only
        lo = max(c1["false_per_turbine_year"].min(), c3["false_per_turbine_year"].min())
        hi = min(c1["false_per_turbine_year"].max(), c3["false_per_turbine_year"].max())
        g = np.geomspace(lo, hi, 400)
        diff = np.array([interp(c3, f) - interp(c1, f) for f in g])
        above = diff > 0
        # smallest grid rate such that 3-day > 1-day for all rates >= it
        fx = np.nan
        if above[-1]:
            j = len(g) - 1
            while j > 0 and above[j - 1]:
                j -= 1
            fx = g[j]
        first_any = g[np.argmax(above)] if above.any() else np.nan
        sg = np.sign(diff)
        cross_at = [
            float(g[i + 1]) for i in np.flatnonzero(np.diff(sg) != 0)
        ]  # descriptive extra: every sign change of 3d - 1d
        n_cross = int((np.diff(np.sign(diff)) != 0).sum())
        summ.append(
            {
                "scope": s,
                "quantity": "crossover_rate_3d_above_1d_for_all_higher",
                "value": fx,
                "note": f"common range {lo:.3g}-{hi:.3g}; sign changes {n_cross}; lowest rate with 3d>1d anywhere {first_any:.3g}",
            }
        )
        summ.append({"scope": s, "quantity": "sign_change_rates_of_3d_minus_1d", "value": cross_at[0] if cross_at else np.nan,
                     "note": "rates " + ";".join(f"{v:.3g}" for v in cross_at) + f"; sign below first change {'+' if sg[0] > 0 else '-'}"})  # fmt: skip
        for bud in BUDGETS:
            r1, r3 = interp(c1, bud), interp(c3, bud)
            summ.append(
                {
                    "scope": s,
                    "quantity": f"recall_1d_at_{bud}",
                    "value": r1,
                    "note": "interpolated" if not np.isnan(r1) else "outside curve range",
                }
            )
            summ.append(
                {
                    "scope": s,
                    "quantity": f"recall_3d_at_{bud}",
                    "value": r3,
                    "note": "interpolated" if not np.isnan(r3) else "outside curve range",
                }
            )
        summ.append(
            {
                "scope": s,
                "quantity": "curve_range_1d",
                "value": np.nan,
                "note": f"{c1['false_per_turbine_year'].min():.3g}-{c1['false_per_turbine_year'].max():.3g}",
            }
        )
        summ.append(
            {
                "scope": s,
                "quantity": "curve_range_3d",
                "value": np.nan,
                "note": f"{c3['false_per_turbine_year'].min():.3g}-{c3['false_per_turbine_year'].max():.3g}",
            }
        )
        summ.append({"scope": s, "quantity": "n_faults", "value": float(c1["n_faults"].iloc[0]), "note": ""})
    pd.DataFrame(summ).assign(curve_run=tb["_run"], review_wind_run=rw["_run"], review_wind_k_run=rk["_run"]).to_csv(
        OUT / "summary.csv", index=False
    )
    print(pd.DataFrame(summ).to_string())
    print(
        curves[curves.kind == "competitor"][
            ["method", "scope", "false_per_turbine_year", "recall", "precision", "n_faults"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
