# type: ignore
# ruff: noqa: E501, E731
"""H9 and H10 of ``review20_prestatement.md`` into ``results/review20/*.csv``, from stored clean runs only (``review11``: A1 per-stop table at the duration rule's
count, deficit days with the three-day cut, H1 classes; ``review9`` F1 table for the median daily energy per turbine and the F1 model; ``review9`` F2 tallies for 2025).
No new simulation. Bootstrap as ``review_summarise.boot`` (unit x month, 2000 draws). Run: ``uv run python experiments/review20_summarise.py``."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review20" + SUF)
WIND = ("hot", "penmanshiel", "kelmarsh")
M = "matched:rule_xy"
A, T = ("ours_1d", M), ("ours_3d", M)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
r9 = _load("review9_summarise")


def main() -> None:
    res = rs.latest("review11" + SUF)
    fl = {f["fleet"]: f for f in res["fleets"]}
    prov = {"run": res["_run"], "commit": res["_commit"]}
    OUT.mkdir(parents=True, exist_ok=True)
    h9(fl, prov)
    h10(fl, prov)


def h9(fl, prov) -> None:
    rows = []
    for f in WIND:
        fx = fl[f]
        yrs = np.array([int(s["onset"][:4]) for s in fx["stops"]])
        nd = np.array(fx["n_def"])
        item = rs._item(fx, rs.row_of(fx, *A), rs.row_of(fx, *T))
        for y in sorted(set(yrs)):
            m = yrs == y
            r = {"fleet": f, "year": int(y), "n_stops": int(m.sum()), "P_le2": float((nd[m] <= 2).mean())}
            e1 = np.array(rs.row_of(fx, *A)["episodes"]["det"], bool)[m]
            e3 = np.array(rs.row_of(fx, *T)["episodes"]["det"], bool)[m]
            r |= {"recall_1d": float(e1.mean()), "recall_3d": float(e3.mean()), "d_1d_3d": float(e1.mean() - e3.mean())}
            if m.sum() >= 10:
                b = rs.boot([{**item, "_m": m}], "all", mask_fn=lambda it: it["_m"])
                r |= {"d_lo": b["lo"], "d_hi": b["hi"], "ci": "paired bootstrap"}
            else:
                r |= {"d_lo": np.nan, "d_hi": np.nan, "ci": "n < 10: point only"}
            rows.append(r)
    f2 = pd.read_csv(ROOT / "results" / "review9" / "F2_deficit_day_bins_2025.csv").set_index("bin")
    rows.append({"fleet": "hot", "year": 2025, "n_stops": int(f2.loc["all", "n_stops"]), "P_le2": float((f2.loc["0-1", "n_stops"] + f2.loc["2", "n_stops"]) / f2.loc["all", "n_stops"]),
                 "recall_1d": float(f2.loc["all", "recall_1d"]), "recall_3d": float(f2.loc["all", "recall_3d"]), "d_1d_3d": float(f2.loc["all", "recall_1d"] - f2.loc["all", "recall_3d"]),
                 "d_lo": np.nan, "d_hi": np.nan, "ci": "withheld year, stored F2 tallies (cut 0.145 dev): point only"})  # fmt: skip
    d = pd.DataFrame(rows).assign(**prov)
    d.to_csv(OUT / "H9_year_spread_rows.csv", index=False)
    sp = []
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
    for lab, sel in (
        *[
            (f"{f} (development years, n >= 10)", (d["fleet"] == f) & (d["year"] <= 2024) & (d["n_stops"] >= 10))
            for f in WIND
        ],
        ("hot incl. 2025 (n >= 10)", (d["fleet"] == "hot") & (d["n_stops"] >= 10)),
        ("all farm-years, development years, n >= 10", (d["year"] <= 2024) & (d["n_stops"] >= 10)),
        ("all farm-years incl. hot 2025, n >= 10", d["n_stops"] >= 10),
    ):
        v = d.loc[sel, "P_le2"].to_numpy()
        if not len(v):
            sp.append({"set": lab, "n_farm_years": 0})
            continue
        sp.append(
            {
                "set": lab,
                "n_farm_years": len(v),
                "min": v.min(),
                "max": v.max(),
                "range": v.max() - v.min(),
                "sd_across_years_ddof1": sd(v),
                "mean_unweighted": v.mean(),
            }
        )
    pd.DataFrame(sp).assign(**prov).to_csv(OUT / "H9_year_spread.csv", index=False)


def h10(fl, prov) -> None:
    f1 = pd.read_csv(ROOT / "results" / "review9" / "F1_notice_gained.csv").set_index("scope")
    items, rows = {}, []
    for f in WIND:
        fx = fl[f]
        a, b3 = rs.row_of(fx, *A), rs.row_of(fx, *T)
        ea, eb = a["episodes"], b3["episodes"]
        t1, t3 = np.array(ea["ttd"], float), np.array(eb["ttd"], float)
        acted = np.array([s["cls"] != "none" for s in fx["stops"]])
        both = (t1 >= 0) & (t3 >= 0)
        sel = both & acted
        gain = t3 - t1
        chk = float(gain[both].mean())
        assert abs(chk - f1.loc[f if f != "hot" else "hot", "mean"]) < 1e-9, (f, chk)
        items[f] = {
            "gain": gain[sel],
            "u": np.array(ea["u"])[sel],
            "m": np.array(ea["m"])[sel],
            "nu": len(fx["units"]),
            "nm": len(fx["months"]),
        }
        r = r9.boot_notice([items[f]])
        rate_all = fx["n_episodes"] / fx["unit_years"]
        rate_act = int(acted.sum()) / fx["unit_years"]
        e_med = float(f1.loc[f, "median_daily_energy_per_turbine"])
        model = r["mean"] * rate_act * e_med
        rows.append({"scope": f, "n_acted_stops": int(acted.sum()), "n_both_find_acted": int(sel.sum()), "mean_notice_acted": r["mean"], "mean_lo": r["mean_lo"], "mean_hi": r["mean_hi"],
                     "median_notice_acted": r["median"], "stops_per_turbine_year_all": rate_all, "stops_per_turbine_year_acted": rate_act, "median_daily_energy_kwh": e_med,
                     "model_kwh_per_turbine_year_acted": model, "model_lo": r["mean_lo"] * rate_act * e_med, "model_hi": r["mean_hi"] * rate_act * e_med,
                     "f1_mean_notice": float(f1.loc[f, "mean"]), "f1_model_kwh_per_turbine_year": float(f1.loc[f, "energy_per_turbine_year_model"]),
                     "ratio_to_f1": model / float(f1.loc[f, "energy_per_turbine_year_model"]), "unit_years": fx["unit_years"]})  # fmt: skip
    d = pd.DataFrame(rows)
    uy = d["unit_years"].sum()
    pr = r9.boot_notice(list(items.values()))
    f1_pool = float((d["f1_model_kwh_per_turbine_year"] * d["unit_years"]).sum() / uy)
    ac_pool = float((d["model_kwh_per_turbine_year_acted"] * d["unit_years"]).sum() / uy)
    lo_pool = float((d["model_lo"] * d["unit_years"]).sum() / uy)
    hi_pool = float((d["model_hi"] * d["unit_years"]).sum() / uy)
    d = pd.concat(
        [
            d,
            pd.DataFrame(
                [
                    {
                        "scope": "pooled (turbine-year weighted)",
                        "n_acted_stops": int(d["n_acted_stops"].sum()),
                        "n_both_find_acted": int(d["n_both_find_acted"].sum()),
                        "mean_notice_acted": pr["mean"],
                        "mean_lo": pr["mean_lo"],
                        "mean_hi": pr["mean_hi"],
                        "median_notice_acted": pr["median"],
                        "model_kwh_per_turbine_year_acted": ac_pool,
                        "model_lo": lo_pool,
                        "model_hi": hi_pool,
                        "f1_model_kwh_per_turbine_year": f1_pool,
                        "ratio_to_f1": ac_pool / f1_pool,
                        "unit_years": uy,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    d.assign(**prov).to_csv(OUT / "H10_notice_model_acted.csv", index=False)


if __name__ == "__main__":
    main()
