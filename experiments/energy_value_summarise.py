# type: ignore
# ruff: noqa: E501
"""Tables of ``energy_value_prestatement.md`` into ``results/energy_value/*.csv`` from the latest clean run of ``energy_value``.
Intervals: paired unit x calendar-month bootstrap, 2000 draws (``anomalydetection.blockboot``, seeds 0 / 1 as the recall
intervals); the stops enter with their energy, the (unit, month) cells with their unit-years, so the statistic is MWh per
turbine-year. Run: ``uv run python experiments/energy_value_summarise.py``. EXPLORATORY."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from anomalydetection.blockboot import percentile_interval, stratified_counts, two_way_ratio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "energy_value"
METHODS = ("ours_1d", "leloux_pub", "rule_xy", "papatheou_port")
N_BOOT = 2000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


latest = _load("v6_summarise").latest


def row_of(f: dict, method: str, mode: str) -> dict:
    return next(r for r in f["rows"] if r["method"] == method and r["mode"] == mode)


def stats(f: dict, mode: str) -> dict[str, np.ndarray]:
    """Per-stop kWh columns of one fleet: full, found_full, missed_full, unaddressed per method."""
    full = np.array(f["shortfall_full"])
    out = {"full": full}
    for m in METHODS:
        r = row_of(f, m, mode)
        det = np.array(r["ttd"]) >= 0
        out[f"found_{m}"] = np.where(det, full, 0.0)
        out[f"missed_{m}"] = np.where(det, 0.0, full)
        out[f"after_{m}"] = np.where(det, np.array(r["shortfall_after"]), 0.0)
        out[f"det_{m}"] = det.astype(float)
    return out


def pooled(fleets: dict, mode: str):
    used = [k for k, f in fleets.items() if all(row_of(f, m, mode)["ok"] for m in METHODS)]
    cols = None
    num, den, unit, month, u_str, m_str = [], [], [], [], [], []
    u_off = m_off = 0
    uy = 0.0
    for i, k in enumerate(used):
        f = fleets[k]
        st = stats(f, mode)
        names = list(st)
        cols = names
        n = len(f["stop_unit"])
        cy = np.nan_to_num(np.array(f["cell_years"], dtype=float))  # units x months
        nu, nm = cy.shape
        uu, mm = np.meshgrid(np.arange(nu), np.arange(nm), indexing="ij")
        num.append(
            np.vstack([np.column_stack([st[c] for c in names]) / 1000.0, np.zeros((nu * nm, len(names)))])
        )  # MWh
        den.append(np.concatenate([np.zeros(n), cy.ravel()]))
        unit.append(np.concatenate([f["stop_unit"], uu.ravel()]) + u_off)
        month.append(np.concatenate([f["stop_month"], mm.ravel()]) + m_off)
        u_str += [i] * nu
        m_str += [i] * nm
        u_off += nu
        m_off += nm
        uy += f["unit_years"]
    return (
        used,
        cols,
        np.vstack(num),
        np.concatenate(den),
        np.concatenate(unit).astype(int),
        np.concatenate(month).astype(int),
        np.array(u_str),
        np.array(m_str),
        uy,
    )


def main() -> None:
    res = latest("energy_value")
    fleets = {f["fleet"]: f for f in res["fleets"]}
    modes = sorted({r["mode"] for f in fleets.values() for r in f["rows"]})
    tab, diff, perf = [], [], []
    for mode in modes:
        used, cols, num, den, unit, month, u_str, m_str, uy = pooled(fleets, mode)
        uc = stratified_counts(u_str, N_BOOT, seed=0)
        mc = stratified_counts(m_str, N_BOOT, seed=1)
        d = two_way_ratio(num, den, unit, month, uc, mc)
        point = num.sum(axis=0) / den.sum()
        ix = {c: i for i, c in enumerate(cols)}
        n_stops = sum(len(fleets[k]["stop_unit"]) for k in used)
        nan_share = sum(sum(fleets[k]["n_nan_days"]) for k in used) / sum(sum(fleets[k]["stop_days"]) for k in used)
        for m in METHODS:
            rcl = np.mean(np.concatenate([stats(fleets[k], mode)[f"det_{m}"] for k in used]))
            tab.append({"mode": mode, "method": m, "fleets_used": ",".join(used), "n_stops": n_stops, "recall": rcl,
                        "total_mwh": num[:, ix["full"]].sum(), "found_mwh": num[:, ix[f"found_{m}"]].sum(),
                        "missed_mwh": num[:, ix[f"missed_{m}"]].sum(), "after_alarm_mwh": num[:, ix[f"after_{m}"]].sum(),
                        "unit_years": uy, "total_mwh_ty": point[ix["full"]], "found_mwh_ty": point[ix[f"found_{m}"]],
                        "missed_mwh_ty": point[ix[f"missed_{m}"]], "after_alarm_mwh_ty": point[ix[f"after_{m}"]],
                        "share_nan_stop_days": nan_share,
                        "lost_before_notice_share": 1 - num[:, ix[f"after_{m}"]].sum() / num[:, ix[f"found_{m}"]].sum(),
                        "median_ttd_found_days": float(np.median([t for k in used for t in row_of(fleets[k], m, mode)["ttd"] if t >= 0]))})  # fmt: skip
        for comp in METHODS[1:]:
            # after_alarm: ours minus competitor (positive = ours leaves more energy to act on); missed: competitor minus ours
            # (positive = ours leaves less energy on missed stops)
            for kind, sign in (("after", 1.0), ("missed", -1.0)):
                a, b = ix[f"{kind}_ours_1d"], ix[f"{kind}_{comp}"]
                dd = sign * (d[:, a] - d[:, b])
                lo, hi = percentile_interval(dd)
                p = sign * (point[a] - point[b])
                diff.append({"mode": mode, "quantity": kind, "vs_competitor": comp, "mwh_ty": p, "lo_ty": lo, "hi_ty": hi,
                             "mwh_total": p * uy, "lo_total": lo * uy, "hi_total": hi * uy, "unit_years": uy, "n_stops": n_stops})  # fmt: skip
        for k in fleets:
            perf.append({"mode": mode, "fleet": k, "in_pool": k in used,
                         **{f"ok_{m}": row_of(fleets[k], m, mode)["ok"] for m in METHODS},
                         **{f"recall_{m}": row_of(fleets[k], m, mode)["recall"] for m in METHODS},
                         **{f"realised_{m}": row_of(fleets[k], m, mode)["realised"] for m in METHODS}, "target": row_of(fleets[k], "ours_1d", mode)["target"],
                         "median_peer_kwh": fleets[k]["median_peer_kwh"]})  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tab).to_csv(OUT / "energy_table.csv", index=False)
    pd.DataFrame(diff).to_csv(OUT / "energy_differences.csv", index=False)
    pd.DataFrame(perf).to_csv(OUT / "energy_checks.csv", index=False)
    print(res["_run"], res["_commit"])


if __name__ == "__main__":
    main()
