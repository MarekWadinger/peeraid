# ruff: noqa: E501
"""Tables and PASS / FAIL verdicts of the withheld run (``withheld_hot2025_preregistration.md``).

Reads the latest clean run of ``withheld_hot2025`` (``--exp withheld_hot2025_dry`` for the plumbing check on seen data),
computes the paired unit x month bootstrap (2000 draws, ``blockboot``, seeds 0 / 1 as in ``v6_summarise``; one fleet, so
one stratum for units and one for months) of ours-at-the-competitor's-false-alarm-count minus competitor, Holm over the
three competitors, and applies the pre-registered rules P1-P4 (``verdicts``). Writes ``results/<exp>/summary.csv`` and
``results/<exp>/verdict.json``. Run: ``uv run python experiments/withheld_hot2025_summarise.py``.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import bootstrap_p, holm, percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000
P1_LIMIT = 3.3
"""False outage alarms per turbine-year (exempt count, the measured metric of ``types_wind``)."""
P3_MARGIN = 0.10
MIN_EPISODES = 20
COMPETITORS = ("rule_xy", "peers_leloux", "v2021")


def latest_clean(name: str) -> tuple[dict, str, str]:
    for d in reversed(sorted(p for p in (ROOT / "results" / name).glob("*") if p.is_dir())):
        meta = json.loads((d / "meta.json").read_text())
        if not meta["git_dirty"]:
            gz = d / "result.json.gz"
            res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
            return res, f"{name}/{d.name}", meta["git_commit"]
    raise FileNotFoundError(f"no clean run of {name}")


def boot(ours: dict, comp: dict, n_units: int, n_months: int) -> dict:
    """Paired unit x month bootstrap of recall(ours) - recall(comp) over the scored episodes of the one fleet."""
    a, b = ours["episodes"], comp["episodes"]
    assert a["u"] == b["u"] and a["m"] == b["m"], "episode tables not paired"
    n = len(a["u"])
    if n == 0:
        return {
            "n": 0,
            "diff": np.nan,
            "lo": np.nan,
            "hi": np.nan,
            "p": np.nan,
            "recall_ours": np.nan,
            "recall_comp": np.nan,
        }
    num = np.column_stack([a["det"], b["det"]])
    den = np.ones(n)
    uc = stratified_counts(np.zeros(n_units, dtype=int), N_BOOT, seed=0)
    mc = stratified_counts(np.zeros(n_months, dtype=int), N_BOOT, seed=1)
    d = two_way_ratio(num, den, np.asarray(a["u"], dtype=int), np.asarray(a["m"], dtype=int), uc, mc)
    diff = d[:, 0] - d[:, 1]
    lo, hi = percentile_interval(diff)
    ra, rb = float(num[:, 0].sum() / n), float(num[:, 1].sum() / n)
    return {"n": n, "diff": ra - rb, "lo": lo, "hi": hi, "p": bootstrap_p(diff), "recall_ours": ra, "recall_comp": rb}


def verdicts(false_rate_exempt: float, comps: dict[str, dict], n_episodes: int) -> dict:
    """Pre-registered rules. ``comps[name]`` has ``ok`` (the match reached the competitor's count), ``diff`` (recall of
    ours matched minus competitor) and ``lo`` (lower end of the 95 % interval).

    P1: false_rate_exempt <= 3.3.  P2 (rule_xy) and P4 (2021 method): matched, diff > 0 and lo > 0 (an unmatched
    competitor is FAIL: nothing is shown).  P3 (Leloux): PASS if not matchable, else diff >= -0.10 (point estimate).
    """
    out = {"exploratory": n_episodes < MIN_EPISODES, "n_episodes": n_episodes}
    out["P1"] = {"pass": bool(false_rate_exempt <= P1_LIMIT), "value": false_rate_exempt, "limit": P1_LIMIT}

    def strict(name: str) -> dict:
        c = comps[name]
        ok = bool(c["ok"]) and c["diff"] > 0 and c["lo"] > 0
        why = (
            "not matchable (nothing shown)"
            if not c["ok"]
            else ("lower bound > 0" if ok else "lower bound <= 0 or diff <= 0")
        )
        return {"pass": bool(ok), "matchable": bool(c["ok"]), "diff": c["diff"], "lo": c["lo"], "reason": why}

    out["P2"] = strict("rule_xy")
    c3 = comps["peers_leloux"]
    if not c3["ok"]:
        out["P3"] = {"pass": True, "matchable": False, "diff": c3["diff"], "reason": "Leloux not matchable"}
    else:
        out["P3"] = {"pass": bool(c3["diff"] >= -P3_MARGIN), "matchable": True, "diff": c3["diff"],
                     "reason": "diff >= -0.10" if c3["diff"] >= -P3_MARGIN else "diff < -0.10"}  # fmt: skip
    out["P4"] = strict("v2021")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="withheld_hot2025")
    args = ap.parse_args()
    res, run, commit = latest_clean(args.exp)
    n_units, n_months = res["n_units"], len(res["months"])
    comp = {r["method"]: r for r in res["competitors"]}
    matched = {r["mode"].split(":", 1)[1]: r for r in res["matched"]}
    rows, mdict = [], {}
    for name in COMPETITORS:
        m, c = matched[name], comp[name]
        b = boot(m, c, n_units, n_months)
        bp = boot(res["outage"], c, n_units, n_months)  # secondary: ours at the published cut vs competitor
        mdict[name] = {"ok": m["ok"], "diff": b["diff"], "lo": b["lo"], "hi": b["hi"], "p": b["p"]}
        rows.append({
            "competitor": name, "matchable": m["ok"], "target_false_exempt": m["params"]["target_false_exempt"],
            "realised_false_exempt": m["params"]["realised_false_exempt"], "d_big": m["params"]["d_big"],
            "n_episodes": b["n"], "recall_ours_matched": b["recall_ours"], "recall_competitor": b["recall_comp"],
            "diff": b["diff"], "ci_lo": b["lo"], "ci_hi": b["hi"], "p": b["p"],
            "precision_ours_matched": m["metrics"]["precision"], "precision_competitor": c["metrics"]["precision"],
            "delay_median_ours_matched": m["metrics"]["ttd_median"], "delay_median_competitor": c["metrics"]["ttd_median"],
            "competitor_false_per_turbine_year_exempt": c["metrics"]["false_rate_exempt"],
            "published_diff": bp["diff"], "published_ci_lo": bp["lo"], "published_ci_hi": bp["hi"],
        })  # fmt: skip
    t = pd.DataFrame(rows)
    p = np.where(t["matchable"], t["p"], 1.0)  # an unmatched competitor stays in the family with p = 1
    t["p_holm"] = holm(p)
    o = res["outage"]["metrics"]
    v = verdicts(o["false_rate_exempt"], mdict, res["n_episodes"])
    v["holm_p"] = dict(zip(t["competitor"], [float(x) for x in t["p_holm"]], strict=True))
    v["run"], v["commit"] = run, commit
    v["ours_published"] = {k: o[k] for k in ("n_open", "n_false", "n_false_exempt", "n_detected", "n_episodes", "recall",
                                             "precision", "false_rate_raw", "false_rate_exempt", "open_rate", "ttd_median",
                                             "ttd_p90", "unit_years")}  # fmt: skip
    pm = res["persistent"]["metrics"]
    v["persistent_published_secondary"] = {k: pm[k] for k in ("n_open", "n_false", "n_false_exempt", "n_detected",
                                                              "recall", "precision", "false_rate_raw", "false_rate_exempt",
                                                              "open_rate")}  # fmt: skip
    v["competitors_published"] = {n: {k: c["metrics"][k] for k in ("n_open", "n_false", "n_false_exempt", "n_detected",
                                                                  "n_episodes", "recall", "precision", "false_rate_raw",
                                                                  "false_rate_exempt", "ttd_median", "ttd_p90")}
                                  for n, c in comp.items()}  # fmt: skip
    out_dir = ROOT / "results" / args.exp
    t.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2, default=float) + "\n")
    print(f"run {run} commit {commit[:7]} episodes {res['n_episodes']} unit-years {res['unit_years']:.3f}")
    print(t.round(3).to_string())
    print(json.dumps({k: v[k] for k in ("exploratory", "P1", "P2", "P3", "P4")}, indent=2, default=float))


if __name__ == "__main__":
    main()
