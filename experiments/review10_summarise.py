# type: ignore
# ruff: noqa: E501
"""Tables of G1 of ``review10_prestatement.md`` into ``results/review10/g1_variants.csv`` from the latest clean run of ``review10_g1``.

Per label variant (Hill of Towie merge gap x dominance; Penmanshiel and Kelmarsh at their published labels), scopes hot and pooled:
stops, share with at most two deficit days (variant's matched three-day cut), recalls 1 d / 3 d / duration rule, both paired differences with
the unit x month bootstrap of ``review_summarise.compare`` (2000 draws), matched cuts and realised / target false counts.
Run: ``uv run python experiments/review10_summarise.py``.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review10" + SUF)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
A = ("ours_1d", "matched:rule_xy")
D = ("rule_xy", "published")
T = ("ours_3d", "matched:rule_xy")


def main() -> None:
    res = rs.latest("review10_g1" + SUF)
    cub = {f["fleet"]: f for f in res["fleets"] if f["variant"] == "published"}
    hots = {f["variant"]: f for f in res["fleets"] if f["fleet"] == "hot"}
    out = []
    for variant, hot in hots.items():
        fl = {"hot": hot, **cub}
        pa = {r["scope"]: r for r in rs.compare(fl, A, D, {}, bins=("all",)) if r["bin"] == "all"}
        pb = {r["scope"]: r for r in rs.compare(fl, A, T, {}, bins=("all",)) if r["bin"] == "all"}
        for scope in ("hot", "pooled"):
            used = ["hot", *cub] if scope == "pooled" else ["hot"]
            n_def = np.concatenate([np.asarray(fl[f]["n_def"]) for f in used])
            cuts = {nm: {f: rs.row_of(fl[f], *k)["knob"] for f in used} for nm, k in (("c1", A), ("c3", T))}
            ratio = {
                f: rs.row_of(fl[f], *A)["params"]["realised_false_exempt"]
                / rs.row_of(fl[f], *A)["params"]["target_false_exempt"]
                for f in used
            }
            ratio3 = {
                f: rs.row_of(fl[f], *T)["params"]["realised_false_exempt"]
                / rs.row_of(fl[f], *T)["params"]["target_false_exempt"]
                for f in used
            }
            ok = all(rs.row_of(fl[f], *k).get("ok") is not False for f in used for k in (A, T))
            out.append({
                "variant": variant, "merge_hours": hot["merge_hours"], "dominance": hot["dominance"], "scope": scope,
                "n_stops": len(n_def), "share_le2_deficit_days": float((n_def <= 2).mean()),
                "recall_1d": pa[scope]["recall_a"], "recall_3d": pb[scope]["recall_b"], "recall_duration_rule": pa[scope]["recall_b"],
                "d_1d_3d": pb[scope]["diff_a_minus_b"], "d_1d_3d_lo": pb[scope]["diff_lo"], "d_1d_3d_hi": pb[scope]["diff_hi"],
                "d_1d_dur": pa[scope]["diff_a_minus_b"], "d_1d_dur_lo": pa[scope]["diff_lo"], "d_1d_dur_hi": pa[scope]["diff_hi"],
                "cut_1d": ";".join(f"{f}={v:.4f}" for f, v in cuts["c1"].items()),
                "cut_3d": ";".join(f"{f}={v:.4f}" for f, v in cuts["c3"].items()),
                "match_ratio_1d": ";".join(f"{f}={v:.3f}" for f, v in ratio.items()),
                "match_ratio_3d": ";".join(f"{f}={v:.3f}" for f, v in ratio3.items()),
                "all_matches_ok": ok, "run": res["_run"], "commit": res["_commit"],
            })  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / "g1_variants.csv", index=False)
    pd.DataFrame(res["label_counts"]).to_csv(OUT / "g1_label_counts.csv", index=False)


if __name__ == "__main__":
    main()
