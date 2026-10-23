# type: ignore
# ruff: noqa: E501
"""Aggregate the ``types_*`` runs into ``results/types/*.csv`` and print the tables of ``research/results/alarm_types.md``.

Reads the latest clean run of ``types_wind``, ``types_pv``, ``types_pvdata`` and, for the competitors (published settings),
the stored ``v6_wind_*`` and ``v6_pv`` runs (not rerun). Wind: unit x month paired bootstrap of the recall difference
(``v6_summarise._boot``, 2000 draws). PV injected: per-seed recall, mean +- sd, difference with a t interval over seeds.
Run: ``uv run python experiments/types_summarise.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "types"
WIND = ("hot", "penmanshiel", "kelmarsh")
COMP_WIND = ("rule_xy", "peers_leloux", "v2021")
COMP_PV = ("rule_xy", "peers_leloux", "ali_peer_index", "v2021")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v6s = _load("v6_summarise")


def _pooled_wind(rows: list[dict], name: str) -> dict:
    """Pool the per-fleet rows (metrics + episode tables) of one method."""
    m = [r["metrics"] for r in rows]
    ttd = np.concatenate([np.asarray(r["episodes"]["ttd"]) for r in rows])
    d = ttd[ttd >= 0]
    n_open = sum(x["n_open"] for x in m)
    return {
        "method": name, "n_episodes": int(sum(x["n_episodes"] for x in m)),
        "recall": float(sum(x["n_detected"] for x in m) / sum(x["n_episodes"] for x in m)),
        "precision": float((n_open - sum(x["n_false"] for x in m)) / n_open) if n_open else float("nan"),
        "delay_median": float(np.median(d)), "delay_p90": float(np.percentile(d, 90)),
        "fa_per_unit_year": float(sum(x["n_false_exempt"] for x in m) / sum(x["unit_years"] for x in m)),
        "unit_years": float(sum(x["unit_years"] for x in m)),
    }  # fmt: skip


def outage_wind(tw: dict, runs: dict) -> pd.DataFrame:
    ours = {f["fleet"]: f["outage"] for f in tw["fleets"]}
    out = []
    for scope in (*WIND, "pooled"):
        fl = list(WIND) if scope == "pooled" else [scope]
        out.append({"scope": scope, **_pooled_wind([ours[f] for f in fl], "ours_outage_type")})
        for comp in COMP_WIND:
            row = _pooled_wind([v6s.row(runs[f], comp, "published") for f in fl], comp)
            # pair: v6_summarise._boot reads rows "simple" / "matched:<comp>" for ours and (comp, "published")
            fake = {
                f: {"units": runs[f]["units"], "months": runs[f]["months"],
                    "rows": [{"method": "simple", "mode": f"matched:{comp}", "episodes": ours[f]["episodes"]},
                             v6s.row(runs[f], comp, "published")]}
                for f in fl
            }  # fmt: skip
            for f in fl:
                a, b = ours[f]["episodes"], v6s.row(runs[f], comp, "published")["episodes"]
                assert a["u"] == b["u"] and a["m"] == b["m"], "episode tables not paired"
            diff, lo, hi, p, ra, rb, n = v6s._boot(fake, fl, comp)
            out.append({"scope": scope, **row, "diff_recall_ours_minus_comp": diff, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


def _per_seed(f: pd.DataFrame) -> pd.Series:
    return f.groupby(["fleet", "seed"])["detected"].mean()


def _pv_rows(tp: dict, v6: dict) -> pd.DataFrame:
    mine = pd.DataFrame(tp["faults"])
    mc = pd.DataFrame(tp["copies"])
    mcl = pd.DataFrame(tp["clean"])
    sf, sc, scl = pd.DataFrame(v6["faults"]), pd.DataFrame(v6["copies"]), pd.DataFrame(v6["clean"])
    out = []
    for typ, kind in (("outage", "outage"), ("persistent", "step"), ("slow", "ramp")):
        a = mine[mine["kind"] == kind].reset_index(drop=True)
        ac = mc[mc["kind"] == kind]
        key = ["fleet", "seed", "depth", "duration"]
        uy = float(mcl["unit_years"].sum())
        n_clean = {"outage": mcl["n_outage"].sum(), "persistent": mcl["n_persistent"].sum(),
                   "slow": mcl["n_report_lines"].sum()}[typ]  # fmt: skip
        ours = _pv_row("ours", a, ac, n_clean / uy)
        ours["recall_diff"] = ours["recall_diff_lo"] = ours["recall_diff_hi"] = np.nan
        rows = [ours]
        for comp in COMP_PV:
            b = sf[(sf["method"] == comp) & (sf["kind"] == kind)].reset_index(drop=True)
            assert a[key].equals(b[key]), "injected faults differ from the stored v6_pv run"
            bc = sc[(sc["method"] == comp) & (sc["kind"] == kind)]
            cl = scl[scl["method"] == comp]
            r = _pv_row(
                comp, b, bc.rename(columns={"n_episodes": "n_alarms"}), cl["n_open"].sum() / cl["unit_years"].sum()
            )
            d = _per_seed(a).sub(_per_seed(b))
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            r["recall_diff"], r["recall_diff_lo"], r["recall_diff_hi"] = d.mean(), d.mean() - half, d.mean() + half
            rows.append(r)
        out += [{"type": typ, "kind": kind, **r} for r in rows]
    return pd.DataFrame(out)


def _pv_row(name: str, f: pd.DataFrame, c: pd.DataFrame, fa: float) -> dict:
    ps = _per_seed(f)
    d = f.loc[f["detected"], "delay"].astype(float)
    return {
        "method": name, "n_faults": len(f), "recall": ps.mean(), "recall_sd": ps.std(ddof=1),
        "precision": c["n_true"].sum() / max(c["n_alarms"].sum(), 1),
        "delay_median": d.median(), "delay_p90": d.quantile(0.9), "fa_per_unit_year": fa,
    }  # fmt: skip


def fleet_wide(tw: dict, tp: dict) -> pd.DataFrame:
    rows = []
    for f in tw["fleets"]:
        n_unit = f["n_outage_open"] + f["n_persistent_open"]
        s = np.asarray(f["event_sizes"])
        rows.append({"fleet": f["fleet"], "n_units": f["n_units"], "unit_alarms": n_unit, "group_events": f["n_events"],
                     "folded": f["n_folded_openings"], "folded_share": f["n_folded_openings"] / max(n_unit, 1),
                     "alarms_per_event_median": float(np.median(s)) if len(s) else np.nan,
                     "alarms_per_event_max": int(s.max()) if len(s) else 0,
                     "folded_outage": f["n_folded_outage"], "folded_outage_in_labelled_fault": f["n_folded_outage_in_fault"],
                     "unit_years": f["unit_years"]})  # fmt: skip
    for f in tp["clean"]:
        n_unit = f["n_outage"] + f["n_persistent"]
        s = np.asarray(f["event_sizes"])
        rows.append({"fleet": f"pv_{f['fleet']}_clean", "n_units": f["n_units"], "unit_alarms": n_unit,
                     "group_events": f["n_events"], "folded": f["n_folded"], "folded_share": f["n_folded"] / max(n_unit, 1),
                     "alarms_per_event_median": float(np.median(s)) if len(s) else np.nan,
                     "alarms_per_event_max": int(s.max()) if len(s) else 0, "unit_years": f["unit_years"]})  # fmt: skip
    return pd.DataFrame(rows)


def stops_table(tw: dict) -> pd.DataFrame:
    s = next(f for f in tw["fleets"] if f["fleet"] == "hot")["stops"]
    u = np.asarray(s["units_in_stop_on_open_day"])
    return pd.DataFrame([{
        "truth_fleet_wide_stop_runs": s["n_truth_runs"], "truth_detected": s["n_truth_detected"],
        "delay_median": float(np.median(s["delays"])) if s["delays"] else np.nan,
        "group_events": len(u), "events_matched_to_a_truth_run": s["n_events_matched"],
        "events_with_a_unit_in_stop_on_open_day": int((u >= 1).sum()),
        "max_share_of_units_in_stop": s["any_stop_day_share_of_units_max"],
    }])  # fmt: skip


def pv_data(td: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd.DataFrame(td["episodes"])
    miss = e["outage_delay"].isna()
    e["uncaught_no_residual"] = (miss & (e["residual_days"] == 0)).astype(int)
    e["uncaught_alarm_open"] = (miss & (e["residual_days"] > 0) & e["outage_open_before"]).astype(int)
    e["uncaught_other"] = (miss & (e["residual_days"] > 0) & ~e["outage_open_before"]).astype(int)
    agg = {
        "episodes": ("unit", "size"),
        "data_alarm": ("data_delay", lambda s: int(s.notna().sum())),
        "outage_type": ("outage_delay", lambda s: int(s.notna().sum())),
        "persistent_type": ("persistent_delay", lambda s: int(s.notna().sum())),
        "data_delay_median": ("data_delay", "median"),
        "outage_delay_median": ("outage_delay", "median"),
        "outage_uncaught_no_residual": ("uncaught_no_residual", "sum"),
        "outage_uncaught_alarm_already_open": ("uncaught_alarm_open", "sum"),
        "outage_uncaught_other": ("uncaught_other", "sum"),
    }
    g = e.groupby(["fleet", "kind"]).agg(**agg).reset_index()
    tot = e.groupby("kind").agg(**agg).reset_index().assign(fleet="both")
    f = pd.DataFrame(td["fleets"])
    f["data_alarms_per_unit_year"] = f["n_data_alarms"] / f["unit_years"]
    f["share_in_label"] = f["n_data_alarms_in_label"] / f["n_data_alarms"]
    return pd.concat([g, tot], ignore_index=True), f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tw, tp, td = (v6s.latest(n) for n in ("types_wind", "types_pv", "types_pvdata"))
    runs = {f: v6s.latest(f"v6_wind_{f}") for f in WIND}
    v6 = v6s.latest("v6_pv")
    prov = [{"experiment": r["_run"], "commit": r["_commit"]} for r in (tw, tp, td, v6, *runs.values())]
    tables = {"outage_wind": outage_wind(tw, runs), "pv_types": _pv_rows(tp, v6), "fleet_wide": fleet_wide(tw, tp),
              "stops_hot": stops_table(tw), "provenance": pd.DataFrame(prov)}  # fmt: skip
    tables["pvdata_episodes"], tables["pvdata_fleets"] = pv_data(td)
    for k, t in tables.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"== {k}\n{t.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
