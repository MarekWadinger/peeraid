# type: ignore
# ruff: noqa: E501
"""Tables of ``research/results/wind_workload.md`` from the latest clean ``wind_workload`` run -> ``results/wind_workload/*.csv``."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "wind_workload"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ts = _load("types_summarise")
v6s = ts.v6s
WIND = ts.WIND
COMP = ts.COMP_WIND


def r(f, method, mode):
    return next(x for x in f["rows"] if x["method"] == method and x["mode"] == mode)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    w = v6s.latest("wind_workload")
    by = {f["fleet"]: f for f in w["fleets"]}
    off = v6s.latest("types_wind")  # existing run: outage-only alarms per turbine-year
    off_by = {f["fleet"]: f for f in off["fleets"]}
    rows = []
    for scope in (*WIND, "pooled"):
        fl = list(WIND) if scope == "pooled" else [scope]
        uy = sum(by[f]["unit_years"] for f in fl)
        row = {"scope": scope, "d_small": ",".join(str(by[f]["d_small"]) for f in fl)}
        for kind in ("outage", "persistent", "combined"):
            p = ts._pooled_wind([r(by[f], kind, "frozen") for f in fl], kind)
            row |= {
                f"{kind}_{k}": p[k] for k in ("recall", "precision", "delay_median", "delay_p90", "fa_per_unit_year")
            }
            row[f"{kind}_alarms_per_ty"] = sum(r(by[f], kind, "frozen")["metrics"]["n_open"] for f in fl) / uy
            row[f"{kind}_n_episodes"] = p["n_episodes"]
        row["outage_only_existing_run_per_ty"] = sum(
            r(off_by[f], "outage_type", "published")["metrics"]["n_open"]
            if False
            else off_by[f]["outage"]["metrics"]["n_open"]
            for f in fl
        ) / sum(off_by[f]["unit_years"] for f in fl)
        row["hist_rate_at_chosen_d"] = sum(
            by[f]["hist_rate_by_d"][f"{by[f]['d_small']:.2f}"] * by[f]["hist_unit_years"] for f in fl
        ) / sum(by[f]["hist_unit_years"] for f in fl)
        row["grid_reached"] = all(by[f]["grid_reached"] for f in fl)
        rows.append(row)
    main_t = pd.DataFrame(rows)

    m_rows = []
    for comp in COMP:
        for scope in (*WIND, "pooled"):
            fl0 = list(WIND) if scope == "pooled" else [scope]
            fl = [f for f in fl0 if r(by[f], "combined", f"matched:{comp}")["ok"]]
            if not fl:
                m_rows.append({"vs": comp, "scope": scope, "comparable": False})
                continue
            ours = {f: r(by[f], "combined", f"matched:{comp}") for f in fl}
            theirs = {f: r(by[f], comp, "published") for f in fl}
            fake = {
                f: {"units": by[f]["units"], "months": by[f]["months"],
                    "rows": [{"method": "simple", "mode": f"matched:{comp}", "episodes": ours[f]["episodes"]},
                             {"method": comp, "mode": "published", "episodes": theirs[f]["episodes"]}]}
                for f in fl
            }  # fmt: skip
            diff, lo, hi, p, ra, rb, n = v6s._boot(fake, fl, comp)
            po, pt = ts._pooled_wind(list(ours.values()), "o"), ts._pooled_wind(list(theirs.values()), comp)
            m_rows.append({"vs": comp, "scope": scope, "comparable": True, "fleets_used": ",".join(fl),
                           "n_episodes": int(n), "recall_ours": ra, "recall_theirs": rb, "diff": diff, "ci_lo": lo,
                           "ci_hi": hi, "fa_ty_both": po["fa_per_unit_year"], "fa_ty_theirs": pt["fa_per_unit_year"],
                           "precision_ours": po["precision"], "precision_theirs": pt["precision"],
                           "delay_ours": po["delay_median"], "delay_theirs": pt["delay_median"],
                           "d_small_used": ",".join(f"{ours[f]['knob']:.3f}" for f in fl)})  # fmt: skip
    matched = pd.DataFrame(m_rows)
    prov = pd.DataFrame([{"experiment": w["_run"], "commit": w["_commit"]}])
    hist = pd.DataFrame(
        [{"fleet": f, "d": d, "hist_rate": v} for f in WIND for d, v in by[f]["hist_rate_by_d"].items()]
    )
    for k, t in {"main": main_t, "matched": matched, "hist_rates": hist, "provenance": prov}.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        if k != "hist_rates":
            print(f"== {k}\n{t.round(3).T.to_string() if k == 'main' else t.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
