# type: ignore
"""Aggregate the ESWA 2024 (safeband / AID) reference-row runs into ``results/eswa2024_reference/*.csv``.

Reads the latest clean runs of ``eswa2024_reference_wind`` and ``eswa2024_reference_pv`` and reuses the bootstrap and
pooling of ``types_summarise`` (same code as the 2021 reference row; no Holm). Also checks that option A reproduces
the stored ``types_wind_opta`` run. Run: ``uv run python experiments/eswa2024_reference_summarise.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eswa2024_reference"
VARIANTS = ("safeband", "safeband_deficit")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ts = _load("types_summarise")
v6s = ts.v6s


_pooled_orig = ts._pooled_wind


def _pooled_nan_safe(rows: list[dict], name: str) -> dict:
    """``types_summarise._pooled_wind`` that returns NaN delays when no episode was detected (zero-recall rows)."""
    if not any(np.any(np.asarray(r["episodes"]["ttd"]) >= 0) for r in rows):
        out = _pooled_orig([{**r, "episodes": {**r["episodes"], "ttd": [0.0]}} for r in rows], name)
        return out | {"delay_median": float("nan"), "delay_p90": float("nan")}
    return _pooled_orig(rows, name)


ts._pooled_wind = _pooled_nan_safe


def _wind_runs(tw: dict) -> dict:
    return {
        f["fleet"]: {
            "units": f["units"],
            "months": f["months"],
            "rows": [r for r in f["matched"] if r["mode"] == "published"],
        }
        for f in tw["fleets"]
    }


def _repro(tw: dict, stored: dict) -> pd.DataFrame:
    keys = ("n_open", "n_false", "n_false_exempt", "n_episodes", "n_detected", "unit_years")
    s = {f["fleet"]: f["outage"]["metrics"] for f in stored["fleets"]}
    rows = []
    for f in tw["fleets"]:
        m = f["outage"]["metrics"]
        rows.append(
            {
                "fleet": f["fleet"],
                **{k: m[k] for k in keys},
                "identical_to_stored": all(m[k] == s[f["fleet"]][k] for k in keys),
            }
        )
    return pd.DataFrame(rows)


def _pv_unmatched(tp: dict) -> pd.DataFrame:
    """NOT part of the pre-stated comparison: where the match failed (our opening count cannot reach the row's), the
    recall of our alarm at the end of its knob bracket, next to the row, by fleet and fault type (mean over seeds)."""
    f = pd.DataFrame(tp["faults"])
    r = pd.DataFrame(tp["ref_faults"])
    m = pd.DataFrame(tp["matched"])
    out = []
    for _, k in m.iterrows():
        kind = {"outage": "outage", "persistent": "step"}[k["type"]]
        a = f[(f["method"] == f"matched:{k['competitor']}") & (f["kind"] == kind) & (f["fleet"] == k["fleet"])]
        b = r[(r["method"] == k["competitor"]) & (r["kind"] == kind) & (r["fleet"] == k["fleet"])]
        out.append({"fleet": k["fleet"], "vs": k["competitor"], "type": k["type"], "row_openings": k["target"],
                    "ours_openings_at_bracket_end": k["n_open"], "ours_knob": k["knob"],
                    "recall_ours": a.groupby("seed")["detected"].mean().mean(),
                    "recall_row": b.groupby("seed")["detected"].mean().mean()})  # fmt: skip
    return pd.DataFrame(out)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tw, tp = v6s.latest("eswa2024_reference_wind"), v6s.latest("eswa2024_reference_pv")
    stored_w = v6s.latest("types_wind_opta")
    ts.COMP_WIND = ts.COMP_PV = VARIANTS
    runs = _wind_runs(tw)
    ref_pv = {
        "faults": [dict(r) for r in tp["ref_faults"]],
        "copies": tp["ref_copies"],
        "clean": [
            {"method": c["method"], "fleet": c["fleet"], "n_open": c["n_open"], "unit_years": c["unit_years"]}
            for c in tp["ref_clean"]
        ],
    }
    ref_pv["copies"] = [dict(c) for c in ref_pv["copies"]]
    tables = {
        "wind_published": ts.outage_wind(tw, runs, "published"),
        "wind_matched": ts.outage_wind(tw, runs, "matched"),
        "pv_published": ts._pv_rows(tp, ref_pv, "published"),
        "pv_matched": ts._pv_rows(tp, ref_pv, "matched"),
        "pv_unmatched_not_prestated": _pv_unmatched(tp),
        "wind_option_a_reproduction": _repro(tw, stored_w),
        "wind_matched_knobs": pd.DataFrame(
            [
                {"fleet": f["fleet"], "mode": r["mode"], **r["params"], "ok": r["ok"]}
                for f in tw["fleets"]
                for r in f["matched"]
                if r["method"] == "outage_type"
            ]
        ),
        "pv_matched_knobs": pd.DataFrame(tp["matched"]).assign(reached=lambda t: t["n_open"] == t["target"]),
        "pv_clean_openings": pd.DataFrame(tp["ref_clean"]).assign(
            per_unit_year=lambda t: t["n_open"] / t["unit_years"]
        ),
        "provenance": pd.DataFrame([{"experiment": r["_run"], "commit": r["_commit"]} for r in (tw, tp, stored_w)]),
    }
    for k, t in tables.items():
        t.to_csv(OUT / f"{k}.csv", index=False)
        print(f"== {k}\n{t.round(3).to_string()}\n")


if __name__ == "__main__":
    main()
