# type: ignore
"""Aggregate variants A (``types_wind`` / ``types_pv``) and C (``*_rolling``) into ``results/split_baselines/*.csv``.

Reuses ``types_summarise`` (same bootstrap, same competitors from the stored v6 runs). Run:
``uv run python experiments/split_baselines_summarise.py``.
"""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "split_baselines"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ts = _load("types_summarise")
v6s = ts.v6s


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {f: v6s.latest(f"v6_wind_{f}") for f in ts.WIND}
    v6 = v6s.latest("v6_pv")
    wind, pv, ramp, prov = [], [], [], []
    for var, sfx in (("A_frozen", ""), ("D_split", "_split")):
        tw, tp = v6s.latest(f"types_wind{sfx}"), v6s.latest(f"types_pv{sfx}")
        prov += [{"variant": var, "run": r["_run"], "commit": r["_commit"]} for r in (tw, tp)]
        for mode in ("published", "matched"):
            wind.append(ts.outage_wind(tw, runs, mode).assign(variant=var, mode=mode))
            pv.append(ts._pv_rows(tp, v6, mode).assign(variant=var, mode=mode))
        f = pd.DataFrame(tp["faults"])
        r = f[(f["kind"] == "ramp") & (f["method"] == "ours_persistent")]
        ps = r.groupby(["fleet", "seed"])["detected"].mean()
        ramp.append({"variant": var, "n_ramps": len(r), "recall": ps.mean(), "recall_sd": ps.std(ddof=1)})
        s = f[(f["kind"] == "ramp") & (f["method"] == "ours")].groupby(["fleet", "seed"])["detected"].mean()
        n_slow = int((f["kind"].eq("ramp") & f["method"].eq("ours")).sum())
        ramp.append(
            {"variant": var + "_slow_report", "n_ramps": n_slow, "recall": s.mean(), "recall_sd": s.std(ddof=1)}
        )
        for fl in tw["fleets"]:
            m = fl["outage"]["metrics"]
            row = {"scope": fl["fleet"], "vs": "published_detail", "variant": var, "mode": "detail"}
            row |= {"false_per_unit_year_exempt": m["false_rate_exempt"], "open_rate": m["open_rate"]}
            row |= {"n_false_exempt": m["n_false_exempt"], "recall": m["n_detected"] / m["n_episodes"]}
            wind.append(pd.DataFrame([row]))
    for k, t in {
        "wind": pd.concat(wind),
        "pv": pd.concat(pv),
        "pv_ramp_persistent": pd.DataFrame(ramp),
        "provenance": pd.DataFrame(prov),
    }.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"== {k}\n{t.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
