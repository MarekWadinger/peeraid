# type: ignore
# ruff: noqa: E501, E731
"""F1, F2, F3 of ``review9_prestatement.md`` into ``results/review9/*.csv``. Reads stored clean runs only (``review3_wind`` floor 24,
``round4_withheld`` + ``review7_d2`` for the 2025 stops, ``review_wind``); daily energy per turbine is read from the development
folds through the library loaders (development years only; the sealed 2025 data are not loaded here). Intervals: unit x month paired
two-way block bootstrap, 2000 draws, seeds 0 / 1 as ``review_summarise``. Run: ``uv run python experiments/review9_summarise.py``.
EXPLORATORY (F2 post hoc)."""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import percentile_interval, stratified_counts

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review9" + SUF)
OUT.mkdir(parents=True, exist_ok=True)
WIND = ("hot", "penmanshiel", "kelmarsh")
N_BOOT = 2000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
latest, row_of = rs.latest, rs.row_of


def wmedian(x, w):
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return x[np.searchsorted(c, 0.5 * c[-1])] if c[-1] > 0 else np.nan


def boot_notice(items):
    """items: list of dicts with gain (n), u (n), m (n), nu, nm (blocks of the farm). Returns point mean/median and intervals."""
    gain = np.concatenate([np.asarray(i["gain"], float) for i in items])
    uo = mo = 0
    unit, month, us, ms = [], [], [], []
    for k, i in enumerate(items):
        unit.append(np.asarray(i["u"], int) + uo)
        month.append(np.asarray(i["m"], int) + mo)
        us += [k] * i["nu"]
        ms += [k] * i["nm"]
        uo += i["nu"]
        mo += i["nm"]
    unit, month = np.concatenate(unit), np.concatenate(month)
    uc = stratified_counts(np.array(us), N_BOOT, seed=0)
    mc = stratified_counts(np.array(ms), N_BOOT, seed=1)
    w = uc[:, unit] * mc[:, month]
    mean_d = (w * gain).sum(1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)
    med_d = np.array([wmedian(gain, wi) for wi in w])
    lo_m, hi_m = percentile_interval(mean_d)
    lo_d, hi_d = percentile_interval(med_d)
    return {"n_stops": len(gain), "mean": float(gain.mean()), "mean_lo": lo_m, "mean_hi": hi_m,
            "median": float(np.median(gain)), "median_lo": lo_d, "median_hi": hi_d}  # fmt: skip


def f1() -> None:
    r3 = latest("review3_wind" + SUF)
    fl = {f["fleet"]: f for f in r3["fleets"] if f["floor"] == 24}
    sc = _load("review_core")._sb._core()
    c = sc.bench_core()
    w3 = _load("review3_wind")
    items, rows = {}, []
    for f in WIND:
        fx = fl[f]
        a = next(r for r in fx["rows"] if r["method"] == "ours_1d")
        b3 = next(r for r in fx["rows"] if r["method"] == "ours_3d")
        assert a["mode"] == b3["mode"] == "matched:rule_xy" and a["ok"] is not False and b3["ok"] is not False
        ea, eb = a["episodes"], b3["episodes"]
        assert ea["u"] == eb["u"] and ea["m"] == eb["m"]
        t1, t3 = np.array(ea["ttd"], float), np.array(eb["ttd"], float)
        both = (t1 >= 0) & (t3 >= 0)
        gain = (t3 - t1)[both]
        items[f] = {
            "gain": gain,
            "u": np.array(ea["u"])[both],
            "m": np.array(ea["m"])[both],
            "nu": len(fx["units"]),
            "nm": len(fx["months"]),
        }
        cache = {}
        fold = w3.hot_fold(c, 24, cache) if f == "hot" else w3.cubico_fold(c, f, 24)
        bench = c.Bench(f, fold=fold)
        vals = bench.ctx.mon.to_numpy(dtype=float).ravel()
        vals = vals[~np.isnan(vals)]
        e_med = float(np.median(vals))
        rate = fx["n_episodes"] / fx["unit_years"]
        r = boot_notice([items[f]])
        rows.append({"scope": f, **r, "n_labelled_stops": fx["n_episodes"], "n_det_1d": int((t1 >= 0).sum()), "n_det_3d": int((t3 >= 0).sum()),
                     "cut_1d": a["knob"], "cut_3d": b3["knob"], "share_gain_pos": float((gain > 0).mean()), "share_gain_neg": float((gain < 0).mean()),
                     "stops_per_turbine_year": rate, "median_daily_energy_per_turbine": e_med, "unit_years": fx["unit_years"],
                     "energy_per_turbine_year_model": r["mean"] * rate * e_med,
                     "energy_per_turbine_year_model_lo": r["mean_lo"] * rate * e_med, "energy_per_turbine_year_model_hi": r["mean_hi"] * rate * e_med})  # fmt: skip
    rows.append({"scope": "pooled", **boot_notice(list(items.values()))})
    pd.DataFrame(rows).to_csv(OUT / "F1_notice_gained.csv", index=False)
    pd.DataFrame([{"run": r3["_run"], "commit": r3["_commit"], "mode": "matched:rule_xy (floor 24)"}]).to_csv(
        OUT / "F1_provenance.csv", index=False
    )


def f2() -> None:
    r4 = latest("round4_withheld")
    d2 = latest("review7_d2")
    f = r4["faults"]
    e1 = row_of(r4, "ours_1d", "matched_exempt:rule_xy")["episodes"]["det"]
    e3 = row_of(r4, "ours_3d", "matched_exempt:rule_xy")["episodes"]["det"]
    f1_ = f["ours_1d|matched_exempt:rule_xy"]
    f3_ = [{"detected": bool(x)} for x in e3]
    st = d2["stops"]
    assert len(st) == len(f1_) == 29
    for s, a in zip(st, f1_, strict=True):
        assert (s["unit"], s["onset"], s["end"]) == (a["unit"], a["onset"], a["end"])
    assert [bool(x) for x in e1] == [x["detected"] for x in f1_]
    kb = lambda n: "0-1" if n <= 1 else ("2" if n == 2 else ">=3")  # noqa: E731
    rows = []
    for k in ("0-1", "2", ">=3", "all"):
        ix = [i for i, s in enumerate(st) if k == "all" or kb(s["n_def_c3"]) == k]
        n = len(ix)
        rows.append({"bin": k, "n_stops": n, "n_det_1d": sum(f1_[i]["detected"] for i in ix), "n_det_3d": sum(f3_[i]["detected"] for i in ix),
                     "recall_1d": sum(f1_[i]["detected"] for i in ix) / n if n else np.nan, "recall_3d": sum(f3_[i]["detected"] for i in ix) / n if n else np.nan,
                     "cut_3d_dev": d2["cut_3d_hot"]})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "F2_deficit_day_bins_2025.csv", index=False)
    pd.DataFrame([{"round4_withheld": r4["_run"], "review7_d2": d2["_run"], "cut_1d_2025_matched": row_of(r4, "ours_1d", "matched_exempt:rule_xy")["knob"],
                   "cut_3d_2025_matched": row_of(r4, "ours_3d", "matched_exempt:rule_xy")["knob"]}]).to_csv(OUT / "F2_provenance.csv", index=False)  # fmt: skip


def f3() -> None:
    w = rs.wind_run("review_wind")
    fl = {k: v for k, v in w.items() if not k.startswith("_")}
    mode = "matched_ext:peers_leloux"
    get = lambda f, m, mo: (
        row_of(fl[f], "ours_1d", mode) if m == "ours_1d" else row_of(fl[f], "peers_leloux", "published")
    )  # noqa: E731
    out = []
    for lab, sub in (("all three farms", WIND), ("without Hill of Towie", ("penmanshiel", "kelmarsh"))):
        f2_ = {f: fl[f] for f in sub}
        rows = rs.compare(
            f2_, ("ours_1d", mode), ("peers_leloux", "published"), {"set": lab}, bins=("all",), fleet_rows=get
        )
        out += [r for r in rows if r["scope"] == "pooled" or lab == "all three farms"]
    df = pd.DataFrame(out)
    df["cut_ours"] = [row_of(fl[s], "ours_1d", mode)["knob"] if s in fl else np.nan for s in df["scope"]]
    df.to_csv(OUT / "F3_low_budget_pooled.csv", index=False)
    pd.DataFrame([{"run": w["_run"], "commit": w["_commit"], "mode": mode}]).to_csv(
        OUT / "F3_provenance.csv", index=False
    )


if __name__ == "__main__":
    f1()
    f2()
    f3()
