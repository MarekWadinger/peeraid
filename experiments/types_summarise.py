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


def outage_wind(tw: dict, runs: dict, mode: str) -> pd.DataFrame:
    """mode "published": ours at d_big 0.5 vs each competitor as published; "matched": ours with d_big set so that its
    exempt false-alarm count equals that competitor's, on each fleet."""
    out = []
    for scope in (*WIND, "pooled"):
        fl_all = list(WIND) if scope == "pooled" else [scope]
        by = {f["fleet"]: f for f in tw["fleets"]}
        if mode == "published":
            out.append(
                {"scope": scope, "vs": "all", **_pooled_wind([by[f]["outage"] for f in fl_all], "ours_outage_type")}
            )
        for comp in COMP_WIND:
            fl = fl_all
            if mode == "matched":  # a fleet whose match did not reach the competitor's count is not comparable: dropped
                fl = [f for f in fl_all if v6s.row({"rows": by[f]["matched"]}, "outage_type", f"matched:{comp}")["ok"]]
                if not fl:
                    continue
            ours = {
                f: (
                    by[f]["outage"]
                    if mode == "published"
                    else v6s.row({"rows": by[f]["matched"]}, "outage_type", f"matched:{comp}")
                )
                for f in fl
            }
            if mode == "matched":
                out.append({"scope": scope, "vs": comp, **_pooled_wind([ours[f] for f in fl], "ours_outage_type"),
                            "fleets_used": ",".join(fl), "fleets_dropped": ",".join(set(fl_all) - set(fl))})  # fmt: skip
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
            out.append(
                {"scope": scope, "vs": comp, **row, "diff_recall_ours_minus_comp": diff, "ci_lo": lo, "ci_hi": hi}
            )
    return pd.DataFrame(out)


def _per_seed(f: pd.DataFrame) -> pd.Series:
    return f.groupby(["fleet", "seed"])["detected"].mean()


def _pv_rows(tp: dict, v6: dict, mode: str) -> pd.DataFrame:
    """mode "published": ours at the spec's thresholds; "matched": ours with the knob set so that its openings on the
    fault-free fleet equal each competitor's (per fleet). The slow-loss report is published only."""
    f = pd.DataFrame(tp["faults"])
    mc = pd.DataFrame(tp["copies"])
    mcl = pd.DataFrame(tp["clean"])
    mm = pd.DataFrame(tp["matched"])
    sf, sc, scl = pd.DataFrame(v6["faults"]), pd.DataFrame(v6["copies"]), pd.DataFrame(v6["clean"])
    uy = float(mcl["unit_years"].sum())
    out = []
    for typ, kind in (("outage", "outage"), ("persistent", "step"), ("slow", "ramp")):
        if mode == "matched" and typ == "slow":
            continue
        key = ["fleet", "seed", "depth", "duration"]
        for comp in COMP_PV:
            meth = f"matched:{comp}" if mode == "matched" else "ours"
            use = list(mcl["fleet"])
            if mode == "matched":  # fleets whose match did not reach the competitor's count are not comparable
                k = mm[(mm["type"] == typ) & (mm["competitor"] == comp)]
                use = list(k.loc[k["n_open"] == k["target"], "fleet"])
                if not use:
                    continue
            uy = float(mcl.loc[mcl["fleet"].isin(use), "unit_years"].sum())
            a = f[(f["method"] == meth) & (f["kind"] == kind) & f["fleet"].isin(use)].reset_index(drop=True)
            ac = mc[(mc["method"] == meth) & (mc["kind"] == kind) & mc["fleet"].isin(use)]
            if mode == "matched":
                n_ours = (
                    mm[(mm["type"] == typ) & (mm["competitor"] == comp) & mm["fleet"].isin(use)]["n_open"].sum() / uy
                )
            else:
                n_ours = {"outage": mcl["n_outage"].sum(), "persistent": mcl["n_persistent"].sum(),
                          "slow": mcl["n_report_lines"].sum()}[typ] / float(mcl["unit_years"].sum())  # fmt: skip
            b = sf[(sf["method"] == comp) & (sf["kind"] == kind) & sf["fleet"].isin(use)].reset_index(drop=True)
            assert a[key].equals(b[key]), "injected faults differ from the stored v6_pv run"
            bc = sc[(sc["method"] == comp) & (sc["kind"] == kind) & sc["fleet"].isin(use)]
            cl = scl[(scl["method"] == comp) & scl["fleet"].isin(use)]
            ours = {
                "type": typ,
                "kind": kind,
                "vs": comp,
                "fleets_used": ",".join(use),
                **_pv_row("ours", a, ac, n_ours),
            }
            theirs = {"type": typ, "kind": kind, "vs": comp, "fleets_used": ",".join(use),
                      **_pv_row(comp, b, bc.rename(columns={"n_episodes": "n_alarms"}), cl["n_open"].sum() / cl["unit_years"].sum())}  # fmt: skip
            d = _per_seed(a).sub(_per_seed(b))
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            ours["recall_diff"], ours["recall_diff_lo"], ours["recall_diff_hi"] = (
                d.mean(),
                d.mean() - half,
                d.mean() + half,
            )
            out += [ours, theirs]
            if mode == "published":  # ours is the same row for every competitor; keep the first only
                pass
    t = pd.DataFrame(out)
    return t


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


BUDGET = {"Reder (failures per turbine-year)": 0.5, "Walgern (onshore)": 3.3, "offshore corrective capacity": 8.0}


def budget(tw: dict) -> pd.DataFrame:
    """Our outage type's rates per turbine-year against the three published budget rungs."""
    rows = []
    for f in tw["fleets"]:
        m = f["outage"]["metrics"]
        rows.append({"fleet": f["fleet"], "openings_per_unit_year": m["open_rate"],
                     "false_per_unit_year_exempt": m["false_rate_exempt"], "false_per_unit_year_raw": m["false_rate_raw"],
                     "unit_alarms_both_types_per_unit_year": (f["n_outage_open"] + f["n_persistent_open"]) / f["unit_years"],
                     **{f"above_{v}": m["open_rate"] > v for v in BUDGET.values()}})  # fmt: skip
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
    tables = {"outage_wind_matched": outage_wind(tw, runs, "matched"), "outage_wind_published": outage_wind(tw, runs, "published"),
              "pv_types_matched": _pv_rows(tp, v6, "matched"), "pv_types_published": _pv_rows(tp, v6, "published"),
              "budget": budget(tw), "fleet_wide": fleet_wide(tw, tp),
              "stops_hot": stops_table(tw), "provenance": pd.DataFrame(prov)}  # fmt: skip
    tables["diag"] = pd.DataFrame(v6s.latest("types_diag")["fleets"])
    tables["matched_pv_knobs"] = pd.DataFrame(tp["matched"]).assign(reached=lambda t: t["n_open"] == t["target"])
    tables["matched_wind_knobs"] = pd.DataFrame(
        [{"fleet": f["fleet"], **r["params"], "ok": r["ok"]} for f in tw["fleets"] for r in f["matched"]]
    )
    tables["pvdata_episodes"], tables["pvdata_fleets"] = pv_data(td)
    for k, t in tables.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"== {k}\n{t.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
