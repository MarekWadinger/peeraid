# type: ignore
# ruff: noqa: E501
"""Aggregate the simple-rule runs into ``results/simple/*.csv`` (EXPLORATORY; every fleet was seen before).

Reads the latest clean (not dirty) run of every ``simple_*`` experiment; prints the tables used in
``research/results/simple_rule.md``. Paired unit x month block bootstrap: the cells (fleet, unit, month) of one domain
are resampled with replacement, 2000 times, seed 0; every method is evaluated on the same resampled cells.
Run: ``uv run python experiments/simple_summarise.py``.
"""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "simple"
FLEETS = ("hot_ho", "hot_design", "penmanshiel", "kelmarsh", "2107", "7333", "9068")
DOMAIN = {"hot_ho": "wind", "hot_design": "wind", "penmanshiel": "wind", "kelmarsh": "wind", "2107": "pv", "7333": "pv",
          "9068": "pv"}  # fmt: skip
N_BOOT = 2000
OFFSET_SHARE = 0.10


def latest(name: str) -> dict:
    runs = sorted((ROOT / "results" / name).glob("*"))
    for d in reversed(runs):
        meta = json.loads((d / "meta.json").read_text())
        if not meta["git_dirty"]:
            gz = d / "result.json.gz"
            res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
            res["_run"] = f"{name}/{d.name}"
            return res
    raise FileNotFoundError(f"no clean run of {name}")


def cells(res: dict, row: dict) -> pd.DataFrame:
    """Per (unit, month) cell sums of one row: years, false, false_ex, openings, episodes, detected, short, det_short."""
    cy = np.asarray(res["cell_years"], dtype=float)
    U, M = cy.shape
    d = {k: np.zeros((U, M)) for k in ("false", "false_ex", "open", "ep", "det", "ep_s", "det_s")}
    t = row["tickets"]
    for u, m, f, fe in zip(t["u"], t["m"], t["false"], t["false_ex"], strict=True):
        d["open"][int(u), int(m)] += 1
        d["false"][int(u), int(m)] += f
        d["false_ex"][int(u), int(m)] += fe
    e = row["episodes"]
    for u, m, det, dur in zip(e["u"], e["m"], e["det"], e["dur"], strict=True):
        d["ep"][int(u), int(m)] += 1
        d["det"][int(u), int(m)] += det
        if dur <= 6:
            d["ep_s"][int(u), int(m)] += 1
            d["det_s"][int(u), int(m)] += det
    df = pd.DataFrame({"years": cy.ravel(), **{k: v.ravel() for k, v in d.items()}})
    return df


def stat(df: pd.DataFrame, what: str) -> float:
    s = df.sum()
    if what in ("false", "false_ex", "open"):
        return float(s[what] / s["years"]) if s["years"] > 0 else float("nan")
    num, den = {"recall": ("det", "ep"), "recall_short": ("det_s", "ep_s")}[what]
    return float(s[num] / s[den]) if s[den] > 0 else float("nan")


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, what: str, seed: int = 0) -> tuple[float, float, float]:
    """a - b with the 95 % percentile interval, paired cells."""
    keep = ((a["years"] > 0) | (a["ep"] > 0)).to_numpy()
    A, B = a[keep].to_numpy(), b[keep].to_numpy()
    cols = list(a.columns)
    i = {c: cols.index(c) for c in cols}

    def val(S: np.ndarray) -> float:
        s = S.sum(axis=0)
        if what in ("false", "false_ex", "open"):
            return s[i[what]] / s[i["years"]] if s[i["years"]] > 0 else np.nan
        num, den = {"recall": ("det", "ep"), "recall_short": ("det_s", "ep_s")}[what]
        return s[i[num]] / s[i[den]] if s[i[den]] > 0 else np.nan

    rng = np.random.default_rng(seed)
    n = len(A)
    diffs = np.empty(N_BOOT)
    for k in range(N_BOOT):
        pick = rng.integers(0, n, n)
        diffs[k] = val(A[pick]) - val(B[pick])
    point = val(A) - val(B)
    return float(point), float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))


def pooled(parts: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(parts, ignore_index=True)


def bench() -> None:
    runs = {f: latest(f"simple_bench_{f}") for f in FLEETS}
    prov = [{"fleet": f, "run": r["_run"]} for f, r in runs.items()]
    pd.DataFrame(prov).to_csv(OUT / "provenance_bench.csv", index=False)
    rows = []
    for f, r in runs.items():
        for x in r["rows"]:
            m = x["metrics"]
            rows.append({"fleet": f, "domain": DOMAIN[f], "method": x["method"], "mode": x["mode"], "eps": x["eps"],
                         "ok": x["ok"], "knob": x["knob"], "unit_years": m["unit_years"], "n_open": m["n_open"],
                         "open_rate": m["open_rate"], "false_rate_raw": m["false_rate_raw"],
                         "false_rate_exempt": m["false_rate_exempt"], "recall": m["recall"],
                         "recall_short": m["recall_short"], "n_short": m["n_short"], "n_episodes": m["n_episodes"],
                         "precision": m["precision"], "f1": m["f1"], "ttd_median": m["ttd_median"],
                         "ttd_p90": m["ttd_p90"], **{k: (x["params"] or {}).get(k) for k in ("window", "d_small", "n")}})  # fmt: skip
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary_bench.csv", index=False)
    off = pd.DataFrame([{"fleet": f, "domain": DOMAIN[f], **r["offset"], "offset_fleet": r["offset"]["share_offset"] >= OFFSET_SHARE,
                         "median_valid_hist_days": r["n_valid_hist_days_median"], "n_units": r["n_units"],
                         "unit_years": r["unit_years"], "n_episodes": r["n_episodes"]} for f, r in runs.items()])  # fmt: skip
    off.to_csv(OUT / "offset_fleets.csv", index=False)
    print("OFFSET\n", off.round(3).to_string())
    print(
        "DEFAULT\n",
        t[t["mode"] == "default"]
        .drop(columns=["knob", "ok", "eps", "window", "d_small", "n", "mode"])
        .round(3)
        .to_string(),
    )

    def row_of(f: str, method: str, mode: str, eps: float | None) -> dict | None:
        for x in runs[f]["rows"]:
            if x["method"] == method and x["mode"] == mode and (eps is None or x["eps"] == eps):
                return x
        return None

    out = []
    offset_fleets = [f for f in FLEETS if runs[f]["offset"]["share_offset"] >= OFFSET_SHARE]
    for dom in ("wind", "pv"):
        fl = [f for f in FLEETS if DOMAIN[f] == dom]
        # H1: default, rule_xy - simple false rate, offset fleets and all fleets
        for label, sel in (("offset_fleets", [f for f in fl if f in offset_fleets]), ("all_fleets", fl)):
            if not sel:
                continue
            a = pooled([cells(runs[f], row_of(f, "rule_xy", "default", None)) for f in sel])
            b = pooled([cells(runs[f], row_of(f, "simple", "default", None)) for f in sel])
            for what in ("false", "false_ex"):
                d, lo, hi = boot_diff(a, b, what)
                out.append({"test": "H1 rule_xy - simple, default", "domain": dom, "set": label, "fleets": ",".join(sel),
                            "metric": what, "rate_ref": stat(a, what), "rate_simple": stat(b, what), "diff": d, "lo": lo, "hi": hi})  # fmt: skip
        # H2 and comparators: matched, simple - reference, per eps
        for eps in (0.25, 0.5, 1.0):
            for ref in ("rule_xy", "peers_leloux", "amr_fast", "ticket_controller"):
                sel = [f for f in fl if (rs := row_of(f, "simple", "matched", eps)) and (rr := row_of(f, ref, "matched", eps))
                       and rs["ok"] and rr["ok"]]  # fmt: skip
                if not sel:
                    continue
                a = pooled([cells(runs[f], row_of(f, "simple", "matched", eps)) for f in sel])
                b = pooled([cells(runs[f], row_of(f, ref, "matched", eps)) for f in sel])
                for what in ("recall_short", "recall"):
                    d, lo, hi = boot_diff(a, b, what)
                    out.append({"test": f"matched simple - {ref}", "domain": dom, "set": f"eps={eps}", "fleets": ",".join(sel),
                                "metric": what, "rate_ref": stat(b, what), "rate_simple": stat(a, what), "diff": d, "lo": lo, "hi": hi})  # fmt: skip
    res = pd.DataFrame(out)
    res.to_csv(OUT / "bootstrap.csv", index=False)
    print("BOOTSTRAP\n", res.drop(columns=["fleets"]).round(3).to_string())
    # sensitivity: pooled over fleets of a domain (sum of counts) per grid point
    s = t[t["mode"] == "sens"].copy()
    s["false_raw"] = s["false_rate_raw"] * s["unit_years"]
    s["false_ex"] = s["false_rate_exempt"] * s["unit_years"]
    s["det"] = s["recall"] * s["n_episodes"]
    g = s.groupby(["domain", "window", "d_small", "n"]).agg(unit_years=("unit_years", "sum"), fr=("false_raw", "sum"), fe=("false_ex", "sum"),
                                                          det=("det", "sum"), ep=("n_episodes", "sum")).reset_index()  # fmt: skip
    g["false_rate_raw"], g["false_rate_exempt"], g["recall"] = (
        g["fr"] / g["unit_years"],
        g["fe"] / g["unit_years"],
        g["det"] / g["ep"],
    )
    g = g.drop(columns=["fr", "fe", "det", "ep", "unit_years"])
    g.to_csv(OUT / "sensitivity_bench.csv", index=False)
    print("SENS\n", g.round(3).to_string())


def case() -> None:
    r = latest("simple_case")
    rows = []
    for x in r["rows"]:
        m, st = x["metrics"], x["metrics"]["story"]
        rows.append({"method": x["method"], **{k: x["params"].get(k) for k in ("window", "d_small", "n")},
                     "n_open": m["n_open"], "rate": m["rate_per_unit_year"], "share_hot": m["share_hot_strings"],
                     "hot_module_share": m["hot_module_share"], "worst_day": m["open_worst_day"], "worst_week": m["open_worst_week"],
                     "modules_alarmed": m["n_modules_alarmed"], "first_167": st["first_open"], "rules_167": ";".join(x["story_rules"]),
                     "alarm_days_167": st["alarm_days"], "rank_167": st["rank_alarm_days"], "outage": x["rule_counts"].get("outage", 0),
                     "persistent": x["rule_counts"].get("persistent", 0)})  # fmt: skip
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary_case.csv", index=False)
    print("CASE", r["_run"], "valid hist days median", r["n_valid_hist_days_median"], "\n", t.round(3).to_string())


def inject() -> None:
    r = latest("simple_inject")
    f = pd.DataFrame(r["faults"])
    pd.DataFrame(r["clean"]).assign(rate=lambda d: d["n_open"] / d["unit_years"]).to_csv(
        OUT / "inject_clean.csv", index=False
    )
    print(
        "INJECT",
        r["_run"],
        "s_star/day",
        r["s_star_per_day"],
        "\n",
        pd.DataFrame(r["clean"]).assign(rate=lambda d: d["n_open"] / d["unit_years"]).round(3).to_string(),
    )
    f["delay_det"] = f["delay"]
    f["s_bin"] = pd.cut(f["s_over_sstar"], [0, 0.5, 1, 2, 100], labels=["<0.5", "0.5-1", "1-2", ">2"])
    per_seed = f.groupby(["fleet", "method", "kind", "depth", "duration", "seed"]).agg(
        det=("detected", "mean"), new=("new_opening", "mean"), delay=("delay_det", "mean"), share=("share_under_alarm", "mean"), n=("detected", "size")).reset_index()  # fmt: skip

    def ci(x: pd.Series) -> tuple[float, float]:
        x = x.dropna()
        if len(x) < 2:
            return float("nan"), float("nan")
        h = 2.093 * x.std(ddof=1) / np.sqrt(len(x))  # t_{0.975, 19}
        return float(x.mean()), float(h)

    rows = []
    for k, g in per_seed.groupby(["fleet", "method", "kind", "depth", "duration"]):
        row = dict(zip(["fleet", "method", "kind", "depth", "duration"], k, strict=True))
        for c in ("det", "new", "delay", "share"):
            row[c], row[c + "_ci"] = ci(g[c])
        row["n_faults"] = int(g["n"].sum())
        row["n_seeds"] = int(g["seed"].nunique())
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary_inject.csv", index=False)
    print(t.round(3).to_string())
    rp = f[(f["kind"] == "ramp")].groupby(["fleet", "method", "s_bin"], observed=True).agg(n=("detected", "size"), detected=("detected", "mean"), new=("new_opening", "mean"), share=("share_under_alarm", "mean")).reset_index()  # fmt: skip
    rp.to_csv(OUT / "inject_ramp_vs_sstar.csv", index=False)
    print("RAMP vs s/s*\n", rp.round(3).to_string())
    pr = f[(f["method"] == "simple") & f["detected"]].groupby(["kind", "first_rule"], dropna=False).size()
    print("first rule\n", pr)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bench()
    case()
    inject()


if __name__ == "__main__":
    main()
