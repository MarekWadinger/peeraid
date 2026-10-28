# type: ignore
"""Aggregate the clean runs of ``journal_op_curve`` and ``journal_case_final`` into ``results/journal_extras/*.csv``.

Writes ``operating_curve.csv``, ``operating_curve_check.csv`` (curve against the stored matched results),
``case_final.csv``, ``case_story.csv`` (module 1.6.7 openings per method and type), ``case_ratio.csv`` (module 1.6.7
over its string median, 7-day median) and ``provenance.csv``.
Run: ``uv run python experiments/journal_extras_summarise.py``.
"""

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "journal_extras"
FLEETS = ("hot", "penmanshiel", "kelmarsh")
STORY = "1.6.7"


def latest(name: str) -> dict:
    """Latest clean run of ``name`` (result dict with ``_run`` and ``_commit``)."""
    for d in sorted((ROOT / "results" / name).glob("*"), reverse=True):
        meta = json.loads((d / "meta.json").read_text())
        if not meta["git_dirty"]:
            gz = d / "result.json.gz"
            res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
            return res | {"_run": f"{name}/{d.name}", "_commit": meta["git_commit"][:7]}
    raise FileNotFoundError(name)


def _pooled(points: list[dict], fleets: list[dict]) -> dict:
    m = [p["metrics"] for p in points]
    d = np.concatenate([np.asarray(p["ttd"]) for p in points])
    d = d[d >= 0]
    n_open = sum(x["n_open"] for x in m)
    ne = sum(x["n_episodes"] for x in m)
    uy = sum(x["unit_years"] for x in m)
    return {
        "n_episodes": int(ne), "n_open": int(n_open), "unit_years": uy,
        "fa_per_unit_year": sum(x["n_false_exempt"] for x in m) / uy,
        "recall": sum(x["n_detected"] for x in m) / ne,
        "precision": (n_open - sum(x["n_false"] for x in m)) / n_open if n_open else float("nan"),
        "delay_median": float(np.median(d)) if len(d) else float("nan"),
    }  # fmt: skip


def curve(res: dict) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(res["grid"]):
        pts = {f["fleet"]: f["points"][i] for f in res["fleets"]}
        for f in res["fleets"]:
            assert abs(f["points"][i]["d_big"] - d) < 1e-12
        for scope in (*FLEETS, "pooled"):
            sel = list(FLEETS) if scope == "pooled" else [scope]
            r = _pooled([pts[s] for s in sel], res["fleets"])
            rows.append({"scope": scope, "d_big": d, "published": abs(d - 0.5) < 1e-12} | r)
    return pd.DataFrame(rows)


def check(c: pd.DataFrame) -> pd.DataFrame:
    """Curve recall at the competitors' false-alarm counts (log-linear interpolation) vs the stored matched rows."""
    wind = pd.read_csv(ROOT / "results" / "split_baselines" / "wind.csv")
    m = wind[(wind["variant"] == "D_split") & (wind["mode"] == "matched") & (wind["method"] == "ours_outage_type")]
    ref = wind[(wind["variant"] == "D_split") & (wind["mode"] == "published")]
    rows = []
    for r in m.itertuples():
        fa = r.fa_per_unit_year
        g = c[(c["scope"] == r.scope) & ~c["published"]].sort_values("fa_per_unit_year")
        g = g.drop_duplicates("fa_per_unit_year")
        x, y = g["fa_per_unit_year"].to_numpy(), g["recall"].to_numpy()
        inside = x.min() <= fa <= x.max()
        # curve recall at fa: linear in log10(fa + 0.01) between neighbouring grid points
        rec = float(np.interp(np.log10(fa + 0.01), np.log10(x + 0.01), y)) if inside else float("nan")
        comp = ref[(ref["scope"] == r.scope) & (ref["vs"] == r.vs)]
        rows.append({"scope": r.scope, "vs": r.vs, "competitor_fa": fa,
"competitor_recall": float(comp["recall"].iloc[0]),
                     "matched_recall_stored": r.recall, "curve_recall_interpolated": rec, "inside_grid_range": inside,
                     "diff_curve_minus_matched": rec - r.recall})  # fmt: skip
    return pd.DataFrame(rows)


def _row(r: dict) -> dict:
    m, s = r["metrics"], r["metrics"]["story"]
    t = r["types"]
    return {
        "method": r["method"], "openings": m["n_open"], "unit_years": m["unit_years"],
        "openings_per_unit_year": m["rate_per_unit_year"], "modules_alarmed": m["n_modules_alarmed"],
        "modules_with_alarm_days": m["n_modules_alarm_days"], "worst_day": m["open_worst_day"],
        "worst_week": m["open_worst_week"], "m167_first_alarm": s["first_open"], "m167_alarm_days": s["alarm_days"],
        "m167_rank_alarm_days": s["rank_alarm_days"], "m167_ties": s["ties_alarm_days"],
        "m167_openings": s["n_tickets"], "outage_openings": t.get("n_outage_open"),
        "persistent_openings": t.get("n_persistent_open"), "folded_outage": t.get("n_folded_outage"),
        "folded_persistent": t.get("n_folded_persistent"), "fleet_wide_events": t.get("n_events"),
        "slow_loss_report_lines": t.get("n_slow_report_lines"),
"slow_loss_report_modules": t.get("n_slow_report_modules"),
        "slow_loss_months": t.get("n_slow_months"), "data_alarms": t.get("n_data_alarms"),
    }  # fmt: skip


def ratio_series() -> pd.DataFrame:
    """Module 1.6.7 over the median of its string (days with string median >= 1.5 kWh), 7-day rolling median."""
    spec = importlib.util.spec_from_file_location("case_core", ROOT / "experiments" / "case_core.py")
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    fold, _ = case.real_fold(60)
    v = fold.X["Values"]
    cols = [u for u in v.columns if u.rsplit(".", 1)[0] == STORY.rsplit(".", 1)[0]]
    med = v[cols].median(axis=1)
    ratio = (v[STORY] / med).where(med >= 1.5)
    r7 = ratio.rolling(7, min_periods=4).median()
    return pd.DataFrame({"date": v.index.strftime("%Y-%m-%d"), "ratio": ratio.to_numpy(), "ratio_7d": r7.to_numpy(),
                         "string_median_kwh": med.to_numpy()})  # fmt: skip


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    oc, cf = latest("journal_op_curve"), latest("journal_case_final")
    c = curve(oc)
    c.to_csv(OUT / "operating_curve.csv", index=False)
    k = check(c)
    k.to_csv(OUT / "operating_curve_check.csv", index=False)
    cases = pd.DataFrame([_row(r) for r in cf["rows"]])
    cases.to_csv(OUT / "case_final.csv", index=False)
    st = [{"method": "ours", **s} for s in cf["ours_story"]]
    for r in cf["rows"]:
        if r["method"] in ("ours", "ours_unfolded"):
            continue
        st += [{"method": r["method"], "type": "alarm", "open": o, "close": e, "folded": False, "carried_in": False}
               for o, e in r["metrics"]["story"]["intervals"]]  # fmt: skip
    pd.DataFrame(st).to_csv(OUT / "case_story.csv", index=False)
    ratio_series().to_csv(OUT / "case_ratio.csv", index=False)
    pd.DataFrame([{"experiment": x["_run"].split("/")[0], "run": x["_run"], "commit": x["_commit"]} for x in (oc, cf)]
                 ).to_csv(OUT / "provenance.csv", index=False)  # fmt: skip
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(c[c["scope"].isin(["pooled", "hot"]) & c["published"]].round(4).to_string())
    print(k.round(4).to_string())
    print(cases.round(3).T.to_string())


if __name__ == "__main__":
    main()
