# type: ignore
# ruff: noqa: E501
"""Aggregate the v6 runs into ``results/v6/*.csv`` and print the four tables of ``research/results/v6.md``.

Reads the latest clean (not dirty) run of every ``v6_*`` experiment and, for CARE, the stored ``results/care_native/``
and ``results/care_repro/`` summaries. Wind: paired unit x month two-way block bootstrap (``blockboot``; 2000 draws,
units resampled within a fleet, months within a fleet, seeds 0 / 1), Holm over the two wind competitors.
Run: ``uv run python experiments/v6_summarise.py``.
"""

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import bootstrap_p, holm, percentile_interval, stratified_counts, two_way_ratio
from anomalydetection.care import care_score, care_unpack_eval

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v6"
WIND = ("hot", "penmanshiel", "kelmarsh")
COMPETITORS = ("rule_xy", "peers_leloux")
PV_COMPETITORS = ("rule_xy", "peers_leloux", "ali_peer_index")
N_BOOT = 2000


def latest(name: str) -> dict:
    for d in reversed(sorted((ROOT / "results" / name).glob("*"))):
        meta = json.loads((d / "meta.json").read_text())
        if not meta["git_dirty"]:
            gz = d / "result.json.gz"
            res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
            res["_run"] = f"{name}/{d.name}"
            res["_commit"] = meta["git_commit"][:7]
            return res
    raise FileNotFoundError(f"no clean run of {name}")


def row(res: dict, method: str, mode: str) -> dict:
    return next(r for r in res["rows"] if r["method"] == method and r["mode"] == mode)


# ─── wind ────────────────────────────────────────────────────────────────────


def wind_published(runs: dict) -> pd.DataFrame:
    out = []
    for f, r in runs.items():
        for x in r["rows"]:
            if x["mode"] != "published":
                continue
            m = x["metrics"]
            out.append({"fleet": f, "method": x["method"], "unit_years": m["unit_years"], "n_false_exempt": m["n_false_exempt"],
                        "fa_per_unit_year": m["false_rate_exempt"], "fa_per_unit_year_raw": m["false_rate_raw"],
                        "recall": m["recall"], "n_episodes": m["n_episodes"], "n_detected": m["n_detected"],
                        "precision": m["precision"], "delay_median": m["ttd_median"], "delay_p90": m["ttd_p90"]})  # fmt: skip
    return pd.DataFrame(out)


def _boot(runs: dict, fleets: list[str], comp: str) -> tuple[float, float, float, float, float, float, float]:
    """Pooled recall(simple matched to comp) - recall(comp): point, lo, hi, p, recall_ours, recall_comp, n episodes."""
    num, den, unit, month, u_str, m_str = [], [], [], [], [], []
    u_off = m_off = 0
    for i, f in enumerate(fleets):
        r = runs[f]
        a, b = row(r, "simple", f"matched:{comp}")["episodes"], row(r, comp, "published")["episodes"]
        assert a["u"] == b["u"] and a["m"] == b["m"]
        n = len(a["u"])
        num.append(np.column_stack([a["det"], b["det"]]))
        den.append(np.ones(n))
        unit.append(np.asarray(a["u"], dtype=int) + u_off)
        month.append(np.asarray(a["m"], dtype=int) + m_off)
        u_str += [i] * len(r["units"])
        m_str += [i] * len(r["months"])
        u_off += len(r["units"])
        m_off += len(r["months"])
    num, den, unit, month = np.vstack(num), np.concatenate(den), np.concatenate(unit), np.concatenate(month)
    uc = stratified_counts(np.array(u_str), N_BOOT, seed=0)
    mc = stratified_counts(np.array(m_str), N_BOOT, seed=1)
    d = two_way_ratio(num, den, unit, month, uc, mc)
    diff = d[:, 0] - d[:, 1]
    lo, hi = percentile_interval(diff)
    ra, rb = num[:, 0].sum() / den.sum(), num[:, 1].sum() / den.sum()
    return float(ra - rb), lo, hi, bootstrap_p(diff), float(ra), float(rb), float(den.sum())


def wind_matched(runs: dict) -> pd.DataFrame:
    out = []
    for comp in COMPETITORS:
        pooled = _boot(runs, list(WIND), comp)
        p_adj = None
        for scope, fl in [*((f, [f]) for f in WIND), ("pooled", list(WIND))]:
            diff, lo, hi, p, ra, rb, n = pooled if scope == "pooled" else _boot(runs, fl, comp)
            fa_t = sum(row(runs[f], comp, "published")["metrics"]["n_false_exempt"] for f in fl)
            fa_o = sum(row(runs[f], "simple", f"matched:{comp}")["metrics"]["n_false_exempt"] for f in fl)
            out.append({"competitor": comp, "scope": scope, "n_episodes": int(n), "false_competitor": fa_t, "false_ours": fa_o,
                        "recall_ours": ra, "recall_competitor": rb, "diff": diff, "lo": lo, "hi": hi, "p": p,
                        "p_holm": p_adj})  # fmt: skip
    t = pd.DataFrame(out)
    sel = t["scope"] == "pooled"
    t.loc[sel, "p_holm"] = holm(t.loc[sel, "p"].to_numpy())
    return t


# ─── CARE ────────────────────────────────────────────────────────────────────


def care_table() -> pd.DataFrame:
    cs = importlib.util.spec_from_file_location("care_summarise", ROOT / "experiments" / "care_summarise.py")
    care_sum = importlib.util.module_from_spec(cs)
    cs.loader.exec_module(care_sum)
    by_farm = {f: latest(f"v6_care_{f.lower()}") for f in ("A", "B", "C")}
    # stored status of every event (same for every method): from the stored care_native runs
    status = {}
    for f in ("a", "b", "c"):
        run = care_sum._latest(f"care_native_{f}")
        for e in json.loads((run / "result.json").read_text())["events"]:
            status[e["event_id"]] = e["status"]
    rows = []
    for subset in ("all95", "scorable"):
        evs = [
            care_unpack_eval(e["evals"]["simple|eps=na|lag=1"], e["event_id"], e["label"])
            for f in ("A", "B", "C")
            for e in by_farm[f]["events"]
            if subset == "all95" or e["status"] == "ok"
        ]
        assert all(
            by_farm[f]["events"][i]["status"] == status[by_farm[f]["events"][i]["event_id"]]
            for f in by_farm
            for i in range(len(by_farm[f]["events"]))
        )
        s = care_score(evs)
        lo, hi = care_sum._bootstrap([evs])
        rows.append({"method": "simple (this run)", "subset": subset, "score": s.score, "score_sd": np.nan, "lo": lo, "hi": hi,
                     "coverage": s.coverage, "earliness": s.earliness, "reliability": s.reliability, "accuracy": s.accuracy,
                     "detected_anomaly": s.n_detected_anomaly, "alarmed_normal": s.n_detected_normal, "n_anomaly": s.n_anomaly,
                     "n_normal": s.n_normal, "source": ",".join(by_farm[f]["_run"] for f in by_farm)})  # fmt: skip
        for f in ("A", "B", "C"):
            evs_f = [
                care_unpack_eval(e["evals"]["simple|eps=na|lag=1"], e["event_id"], e["label"])
                for e in by_farm[f]["events"]
                if subset == "all95" or e["status"] == "ok"
            ]
            if not any(e.label == "anomaly" for e in evs_f) or not any(e.label == "normal" for e in evs_f):
                continue
            sf = care_score(evs_f)
            rows.append({"method": f"simple farm {f}", "subset": subset, "score": sf.score, "detected_anomaly": sf.n_detected_anomaly,
                         "alarmed_normal": sf.n_detected_normal, "n_anomaly": sf.n_anomaly, "n_normal": sf.n_normal})  # fmt: skip
    nat = pd.read_csv(ROOT / "results" / "care_native" / "summary.csv")
    rep = pd.read_csv(ROOT / "results" / "care_repro" / "summary.csv")
    runs = json.loads((ROOT / "results" / "care_native" / "runs.json").read_text())
    for m in ("leloux_pub", "rule_xy"):
        for subset in ("all95", "scorable"):
            x = nat[
                (nat["method"] == m)
                & (nat["selection"] == "all")
                & (nat["subset"] == subset)
                & (nat["lag"].astype(str) == "1")
            ].iloc[0]
            rows.append({"method": f"{m} (stored)", "subset": subset, "score": x.score, "lo": x.score_lo, "hi": x.score_hi,
                         "coverage": x.coverage, "earliness": x.earliness, "reliability": x.reliability, "accuracy": x.accuracy,
                         "detected_anomaly": x.detected_anomaly, "alarmed_normal": x.alarmed_normal, "n_anomaly": x.n_anomaly,
                         "n_normal": x.n_normal, "source": "results/care_native/summary.csv " + json.dumps(runs)})  # fmt: skip
    for subset in ("all95", "scorable"):
        x = rep[
            (rep["version"] == "v6") & (rep["method"] == "ae") & (rep["selection"] == "all") & (rep["subset"] == subset)
        ].iloc[0]
        rows.append({"method": "AE NBM, EnergyFaultDetector 43ee4a2 (stored, 5 seeds)", "subset": subset, "score": x.score_mean, "score_sd": x.score_std,
                     "lo": x.score_lo, "hi": x.score_hi, "coverage": x.coverage_mean, "earliness": x.earliness_mean,
                     "reliability": x.reliability_mean, "accuracy": x.accuracy_mean, "detected_anomaly": x.detected_anomaly_mean,
                     "alarmed_normal": x.alarmed_normal_mean, "n_anomaly": x.n_anomaly, "n_normal": x.n_normal,
                     "source": "results/care_repro/summary.csv"})  # fmt: skip
    return pd.DataFrame(rows)


# ─── PV ──────────────────────────────────────────────────────────────────────


def pv_tables(res: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.DataFrame(res["faults"])
    cp = pd.DataFrame(res["copies"])
    cl = pd.DataFrame(res["clean"])
    cl["fa_per_unit_year"] = cl["n_open"] / cl["unit_years"]
    pub = []
    for (fleet, method), g in f.groupby(["fleet", "method"]):
        per_seed = g.groupby("seed")["detected"].mean()
        d = g.loc[g["detected"], "delay"].astype(float)
        c = cp[(cp.fleet == fleet) & (cp.method == method)]
        c0 = cl[(cl.fleet == fleet) & (cl.method == method)].iloc[0]
        pub.append({"fleet": fleet, "method": method, "fa_per_unit_year": c0["fa_per_unit_year"], "n_clean_open": c0["n_open"],
                    "knob_d_small": c0["knob"], "recall": per_seed.mean(), "recall_sd": per_seed.std(ddof=1),
                    "precision": c["n_true"].sum() / max(c["n_episodes"].sum(), 1), "delay_median": d.median(), "delay_p90": d.quantile(0.9),
                    "n_faults": len(g), "n_seeds": g["seed"].nunique()})  # fmt: skip
    pub = pd.DataFrame(pub)
    rows = []
    for comp in PV_COMPETITORS:
        for kind in ("step", "ramp", "outage", "all"):
            r = {"competitor": comp, "kind": kind}
            for tag, method in (("competitor", comp), ("ours", f"simple_matched:{comp}")):
                g = f[f["method"] == method]
                g = g if kind == "all" else g[g["kind"] == kind]
                ps = g.groupby("seed")["detected"].mean()
                r[f"recall_{tag}"], r[f"sd_{tag}"] = ps.mean(), ps.std(ddof=1)
            g1 = f[f["method"] == f"simple_matched:{comp}"]
            g2 = f[f["method"] == comp]
            if kind != "all":
                g1, g2 = g1[g1["kind"] == kind], g2[g2["kind"] == kind]
            dseed = g1.groupby("seed")["detected"].mean() - g2.groupby("seed")["detected"].mean()
            r["diff"], r["diff_sd"] = dseed.mean(), dseed.std(ddof=1)
            r["n_seeds"] = int(dseed.size)
            r["n_faults_per_method"] = len(g1)
            rows.append(r)
    return pub, pd.DataFrame(rows)


# ─── case ────────────────────────────────────────────────────────────────────


def case_table(res: dict) -> pd.DataFrame:
    rows = []
    for x in res["rows"]:
        m, st = x["metrics"], x["metrics"]["story"]
        rows.append({"method": x["method"], "n_open": m["n_open"], "per_unit_year": m["rate_per_unit_year"], "modules_alarmed": m["n_modules_alarmed"],
                     "share_strings_1_3_1_5": m["share_hot_strings"], "module_share": m["hot_module_share"], "worst_day": m["open_worst_day"],
                     "worst_week": m["open_worst_week"], "first_alarm_1_6_7": st["first_open"], "alarm_days_1_6_7": st["alarm_days"],
                     "rank_alarm_days_1_6_7": st["rank_alarm_days"], "openings_by_rule": json.dumps(x["rule_counts"])})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {f: latest(f"v6_wind_{f}") for f in WIND}
    prov = [{"experiment": r["_run"], "commit": r["_commit"]} for r in runs.values()]
    pub = wind_published(runs)
    pub.to_csv(OUT / "wind_published.csv", index=False)
    mt = wind_matched(runs)
    mt.to_csv(OUT / "wind_matched.csv", index=False)
    knobs = pd.DataFrame(
        [
            {"fleet": f, "mode": x["mode"], **x["params"], "ok": x["ok"]}
            for f, r in runs.items()
            for x in r["rows"]
            if x["mode"].startswith("matched")
        ]
    )
    knobs.to_csv(OUT / "wind_knobs.csv", index=False)
    print(
        "WIND FLEETS",
        {
            f: (r["hist_end"], r["last_day"], r["n_units"], round(r["unit_years"], 1), r["n_episodes"])
            for f, r in runs.items()
        },
    )
    print("TABLE 1 wind\n", pub.round(3).to_string())
    print("TABLE 2\n", mt.round(4).to_string())
    print("KNOBS\n", knobs.round(4).to_string())
    care = care_table()
    care.to_csv(OUT / "care.csv", index=False)
    print("TABLE 3\n", care.drop(columns=["source"]).round(3).to_string())
    pv = latest("v6_pv")
    prov += [{"experiment": pv["_run"], "commit": pv["_commit"]}]
    pvp, pvm = pv_tables(pv)
    pvp.to_csv(OUT / "pv_published.csv", index=False)
    pvm.to_csv(OUT / "pv_matched.csv", index=False)
    print("TABLE 1 pv\n", pvp.round(3).to_string())
    print("TABLE 4\n", pvm.round(3).to_string())
    cs = latest("v6_case")
    prov += [{"experiment": cs["_run"], "commit": cs["_commit"]}]
    ct = case_table(cs)
    ct.to_csv(OUT / "case.csv", index=False)
    print("CASE", cs["n_modules"], cs["n_monitored_rows"], cs["hist_end"], "\n", ct.round(3).to_string())
    for f in ("A", "B", "C"):
        c = latest(f"v6_care_{f.lower()}")
        prov.append({"experiment": c["_run"], "commit": c["_commit"]})
    pd.DataFrame(prov).to_csv(OUT / "provenance.csv", index=False)
    print(pd.DataFrame(prov).to_string())


if __name__ == "__main__":
    main()
