# type: ignore
# ruff: noqa: E501
"""SAFEPROCESS evidence: tables, figures and manifest for claims C1-C4, from STORED runs only (nothing tuned).

Reads the clean runs ``results/bench_<fleet>``, ``bench_fixfold``, ``bench_adt`` and ``safeprocess_cells_<fleet>`` and
writes ``results/safeprocess/`` (CSV, LaTeX tabular, Markdown, vector PDF figures 8.4 cm wide, ``manifest.json``).

Statistics. Two-way (unit x calendar-month) block bootstrap, 2000 resamples (``anomalydetection.blockboot``): units are
resampled within fleet (the two Hill of Towie periods share their 21 turbines, resampled once), months within fleet,
independently. Matched-rate cells that failed matching (flag ``!``: realised openings outside [0.8, 1.25] x target,
including the unmatched Ali cells) are removed before ranking and before Holm; a pair is compared on the fleets where
both methods matched. Zhao 2019 is dropped (see ``DROPPED``). The two scoring tools come from
``anomalydetection.scoring`` (renewal conversion, Poisson oracle).

Usage: ``uv run python experiments/safeprocess_summary.py`` (refuses a dirty tree). ``--redraw-f2`` redraws only the
C2 figure from the stored ``summary.json`` and ``t2_c2_design_rates.csv``, in the manuscript's font (scripts/figstyle.py).
``--redraw-f1`` redraws only the C1 figure from the stored benchmark runs (cell counts, closed-form oracle; no bootstrap).
"""

import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anomalydetection.blockboot import bootstrap_p, holm, percentile_interval, stratified_counts, two_way_ratio
from anomalydetection.scoring import design_rate_per_unit_year, level_for_rate, poisson_oracle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
OUT = RES / "safeprocess"
N_BOOT = 2000
SEED = 0
WIDTH_IN = 8.4 / 2.54  # IFAC single column
HOT = ("hot_ho", "hot_design")


def _load(name: str, folder: Path = HERE):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bf = _load("bench_fixes")
figstyle = _load("figstyle", ROOT / "scripts")  # the manuscript's font and sizes (scripts/figstyle.py)
bs = bf.bs
CORE, WIND, PV, EPS = bf.CORE, bf.WIND, bf.PV, bf.EPS

DROPPED = {
    "zhao2019": "dropped: the port cannot be made faithful on daily data (LAI is an intra-day share over 1-min string currents per combiner box; here one daily value, one fleet-wide peer group, a trailing 30-day LAI), its knee rule differs from Algorithm 2 (descending sort and first positive second difference, not ascending and first peak; strict > on the knee centroid), and its Ali-protocol threshold sits on the LAI cap 1.0 with a strict > (0 alarms, tie artefact)",
    "sign_test": "never alarms on daily data (Gabel's bound needs 5-min aggregates); removed from rankings",
    "farouq_730": "never alarms on daily data (smallest p 1/22 > 0.01); removed from rankings",
}  # fmt: skip
PORT = {  # method -> (paper, status, main deviation of the approximate port)
    "papatheou_evs": ("Papatheou 2015", "approximate port", "regression on the others' mean replaces the power-curve model"),
    "ali_peer_index": ("Ali 2026 (code release only: MIT, commit c3c128a)", "code release, approximate port", "no clear-sky normalisation; history-only threshold; needs >= 6 peers"),
    "leloux_pub": ("Leloux 2014", "approximate port", "fleet/group median replaces correlation-weighted neighbours within 10 km"),
    "cosmo_pub": ("Rogvaldsson 2018 (COSMO)", "approximate port", "Gaussian robust z replaces the uniform conformal z; 30-day mean"),
    "cambron_ewma": ("Cambron 2018", "approximate port", "daily yield ratio replaces a generator-temperature difference; one-sided; < 25 turbines"),
    "skomedal_pub": ("Skomedal 2021", "approximate port", "budget replay of the history (surrogate) replaces the 10-year rule"),
    "rule_xy": ("Severiano 2026", "approximate port", "peer median replaces the physical expectation"),
    "skomedal": ("Skomedal 2021", "approximate port", "budget replay replaces the 10-year rule"),
    "leloux": ("Leloux 2014", "approximate port", "group median replaces neighbour weights"),
    "cosmo": ("Rogvaldsson 2018 (COSMO)", "approximate port", "Gaussian robust z replaces the conformal z"),
    "farouq_exp": ("Farouq 2022", "approximate port", "scalar NCM, one-sided, plug-in peer group, daily data"),
}  # fmt: skip
OURS = ("amr_fast", "amr_sb", "ticket_controller", "fm_frozen", "stack_fast", "fm_fast", "fm_library")
LABELS = {"rule_xy": "rule_xy (Severiano-style)", "ali_peer_index": "Ali code release", "amr_fast": "amr_fast (ours)",
          "ticket_controller": "ticket_controller (ours)", "fm_frozen": "fm_frozen (ours)", "skomedal": "Skomedal-style",
          "leloux": "Leloux-style", "cosmo": "COSMO-style", "amr_sb": "amr_sb (ours)"}  # fmt: skip

# ── provenance ────────────────────────────────────────────────────────────────────────────────────────────────
RUNS: dict[str, str] = {}


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()  # noqa: S603


def latest_run(exp: str) -> Path:
    run = sorted((RES / exp).glob("*"))[-1]
    bs._meta_ok(run)
    RUNS[exp] = f"results/{exp}/{run.name}"
    return run


def load(exp: str) -> dict:
    return bs.read_result(latest_run(exp))


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────
def load_all():
    res = {fl: bs.load_run(fl)[0] for fl in bf.ALL}
    for fl in bf.ALL:
        latest_run(f"bench_{fl}")
    R = bf.frame(res)
    fold = load("bench_fixfold")
    eps_ep = {}
    for f in fold["fleets"]:
        ep = pd.DataFrame(f["episodes"], columns=["unit", "onset", "end"])
        ep["dur"] = (pd.to_datetime(ep["end"]) - pd.to_datetime(ep["onset"])).dt.days + 1
        eps_ep[f["fleet"]] = ep
    return res, R, fold, eps_ep


class Index:
    """Block codes and bootstrap draws of the 7 core fleets (units pooled per physical unit, months per fleet)."""

    def __init__(self, res, eps_ep, pool_hot: bool = True):
        self.units, self.months, ustr, mstr = {}, {}, [], []
        rows = []
        for fl in CORE:
            pool = "hot" if pool_hot and fl in HOT else fl
            for u in res[fl]["units"]:
                if (pool, u) not in self.units:
                    self.units[(pool, u)] = len(self.units)
                    ustr.append(pool)
            for p in pd.period_range(res[fl]["hist_end"][:7], res[fl]["mon_end"][:7], freq="M"):
                self.months[(fl, str(p))] = len(self.months)
                mstr.append(fl)
            ep = eps_ep[fl]
            for k, (u, on, dur) in enumerate(zip(ep["unit"], ep["onset"], ep["dur"], strict=True)):
                rows.append((fl, k, self.units[(pool, u)], self.months[(fl, str(pd.Period(on, freq="M")))], int(dur)))
        self.ep = pd.DataFrame(rows, columns=["fleet", "k", "uc", "mc", "dur"])
        self.pool_hot = pool_hot
        self.U = stratified_counts(pd.factorize(np.array(ustr))[0], N_BOOT, SEED)
        self.M = stratified_counts(pd.factorize(np.array(mstr))[0], N_BOOT, SEED + 1)
        self.ones_M = np.ones_like(self.M)

    def det(self, R, method: str, mode: str, eps: float, drop_unmatched: bool = True) -> np.ndarray:
        """Detected flag per episode (NaN where the cell is missing, or matched and not ok)."""
        out = np.full(len(self.ep), np.nan)
        for fl in CORE:
            r = R[(R.fleet == fl) & (R.method == method) & (R["mode"] == mode) & (R.eps == eps)]
            if not len(r):
                continue
            if mode == "matched" and drop_unmatched and not bool(r.iloc[0]["ok"]):
                continue
            sel = np.flatnonzero((self.ep.fleet == fl).to_numpy())
            out[sel] = (np.asarray(r.iloc[0]["ttd"]) >= 0).astype(float)
        return out

    def draws(self, cols: list[np.ndarray], mask: np.ndarray, unit_only: bool = False) -> np.ndarray:
        idx = np.flatnonzero(mask)
        num = np.column_stack([c[idx] for c in cols])
        e = self.ep.iloc[idx]
        return two_way_ratio(
            num, np.ones(len(idx)), e.uc.to_numpy(), e.mc.to_numpy(), self.U, self.ones_M if unit_only else self.M
        )


def fleets_mask(ix: Index, fleets) -> np.ndarray:
    return ix.ep.fleet.isin(fleets).to_numpy()


def fmt_ci(x, lo, hi, nd=3, sign=False):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(x)} [{f.format(lo)}, {f.format(hi)}]"


# ── C3: Holm with cleaned cells, two-way bootstrap ────────────────────────────────────────────────────────────
def holm_new(ix: Index, R, reps, doms, unit_only=False):
    rows = []
    for dom, fleets in doms.items():
        m_dom = fleets_mask(ix, fleets)
        D = {m: ix.det(R, m, "matched", 0.5) for m in reps}
        pairs = []
        for i in range(len(reps)):
            for j in range(i + 1, len(reps)):
                a, b = reps[i], reps[j]
                ok = m_dom & ~np.isnan(D[a]) & ~np.isnan(D[b])
                if not ok.any():
                    continue
                dr = ix.draws([D[a], D[b]], ok, unit_only)
                d = dr[:, 0] - dr[:, 1]
                lo, hi = percentile_interval(d)
                pa, pb = np.nanmean(D[a][ok]), np.nanmean(D[b][ok])
                pairs.append({"domain": dom, "a": a, "b": b, "fleets used": "+".join(sorted(ix.ep.fleet[ok].unique())),
                              "n episodes": int(ok.sum()), "recall a": pa, "recall b": pb, "diff": pa - pb, "ci_lo": lo, "ci_hi": hi,
                              "p": bootstrap_p(d)})  # fmt: skip
        pr = pd.DataFrame(pairs)
        pr["p Holm"] = holm(pr["p"].to_numpy())
        rows.append(pr)
    return pd.concat(rows, ignore_index=True)


def old_holm(R, eps_ep, reps):
    t, _ = bf.holm_tests(R, eps_ep, reps)
    t = t.copy()
    t["domain"] = np.where(t["domain"].str.startswith("wind"), "wind", "PV")
    return t.rename(columns={"diff": "diff old", "ci_lo": "ci_lo old", "ci_hi": "ci_hi old", "p": "p old", "p Holm": "p Holm old"})[
        ["domain", "a", "b", "recall a", "recall b", "diff old", "ci_lo old", "ci_hi old", "p old", "p Holm old"]
    ]  # fmt: skip


# ── output helpers ───────────────────────────────────────────────────────────────────────────────────────────
MANIFEST: list[dict] = []


def _tex_escape(s) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def write_table(name, claim, df_full, df_show, notes, runs, colfmt=None, caption=""):
    OUT.mkdir(parents=True, exist_ok=True)
    df_full.to_csv(OUT / f"{name}.csv", index=False)
    cf = colfmt or "l" + "r" * (len(df_show.columns) - 1)
    lines = [
        r"\begin{tabular}{" + cf + "}",
        r"\toprule",
        " & ".join(_tex_escape(c) for c in df_show.columns) + r" \\",
        r"\midrule",
    ]
    for _, r in df_show.iterrows():
        lines.append(" & ".join(_tex_escape(v) for v in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        lines += [r"\par\smallskip{\footnotesize " + " ".join(_tex_escape(n) for n in notes) + "}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    MANIFEST.append({"id": name, "kind": "table", "claim": claim, "files": [f"{name}.csv", f"{name}.tex"],
                     "runs": sorted(set(runs)), "caption": caption})  # fmt: skip


def start_fig(h_in=2.3):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 6.5, "axes.linewidth": 0.5, "axes.labelsize": 6.5,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "lines.linewidth": 0.8})  # fmt: skip
    return plt.subplots(figsize=(WIDTH_IN, h_in))


C1_SIX = ["fm_library", "stack_fast", "ticket_controller", "fm_fast", "conformal_peer", "farouq_exp"]
# The C1 figure shows only ports of methods the paper cites, by the paper's name of each (Section 5), else first
# author and year; "tuned" where the port maps the ceiling onto the method's own threshold instead of the published setting.
C1_NAME = {"rule_xy": "Duration rule (Severiano 2026)", "papatheou_evs": "Prediction rule (Papatheou 2015)", "cambron_ewma": "Cambron (2018)", "ali_peer_index": "Peer index (Ali 2026)",
           "leloux_pub": "Peer rule (Leloux 2014)", "cosmo_pub": "COSMO (Rögnvaldsson 2018)", "skomedal_pub": "Skomedal (2021)", "cosmo": "COSMO (Rögnvaldsson 2018), tuned",
           "farouq_exp": "Farouq (2022), tuned", "skomedal": "Skomedal (2021), tuned",
           "leloux": "Peer rule (Leloux 2014), tuned"}  # fmt: skip


def ceiling_rows(f1m: pd.DataFrame) -> pd.DataFrame:
    """The methods drawn in the C1 figure: the ports of cited methods, sorted by their in-band count."""
    return f1m[f1m.method.isin(C1_NAME)].sort_values("in band (ours, of 28)")


def plot_ceiling_vs_band(sel: pd.DataFrame, ceil: dict):
    """C1 figure: cells under the ceiling and in the band per method, in the manuscript's font at column width."""
    plt.rcParams.update({"pdf.fonttype": 42, "axes.linewidth": 0.5, "lines.linewidth": 0.8})
    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.COLUMN_MM / figstyle.MM_PER_INCH, 2.3), layout="constrained")
    names = [C1_NAME[m] for m in sel.method]
    y = np.arange(len(sel))
    # Open circles over filled squares: where both counts are equal the square shows inside the circle.
    # Okabe-Ito orange squares and blue circles, each with its own shape, so the pair reads without colour.
    ok = figstyle.OKABE
    ax.scatter(
        sel["<= eps (field, of 28)"],
        y,
        s=9,
        marker="s",
        color=ok["orange"],
        label=r"$\leq$ ceiling",
        zorder=3,
    )
    ax.scatter(
        sel["in band (ours, of 28)"],
        y,
        s=16,
        facecolors="none",
        edgecolors=ok["blue"],
        linewidths=0.9,
        label="0.5 to 1.2 × ceiling",
        zorder=4,
    )
    figstyle.grid(ax, "x")
    ax.axvline(ceil["p_band"], color=ok["blue"], ls="--", lw=0.8)
    ax.axvline(ceil["p_le_eps"], color=ok["orange"], ls="-.", lw=0.8)
    ax.set_yticks(y, [m + (" *" if r < 0.05 else "") for m, r in zip(names, sel["mean recall eps 0.5"], strict=True)])
    ax.set_ylim(-0.7, len(sel) - 0.3)
    ax.set_xlabel("checks (of 28)")
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, handletextpad=0.2, borderaxespad=0.1,
              columnspacing=0.8)  # fmt: skip
    return fig


def redraw_f1() -> None:
    """Redraw ``f1_c1_ceiling_vs_band.pdf`` from the stored benchmark runs (cell counts and the closed-form oracle; no
    bootstrap)."""
    res, R, _, _ = load_all()
    _, _, ceil, f1m = bf.f1_tables(R, res, bs.tiers())
    fig = plot_ceiling_vs_band(ceiling_rows(f1m), ceil)
    fig.savefig(OUT / "f1_c1_ceiling_vs_band.pdf")
    plt.close(fig)
    print(f"wrote {OUT / 'f1_c1_ceiling_vs_band.pdf'}")


def measured_rates(t2: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Design-row label -> (rate measured on the fleets that can check the design, its ratio to the design)."""
    out = {}
    for label, method in (
        ("Prediction rule (Papatheou 2015) 3.65", "papatheou_evs"),
        ("Peer index (Ali 2026) 3.65", "ali_peer_index"),
        ("Peer rule (Leloux 2014) 1.10", "leloux_pub"),
    ):
        row = t2[(t2["method"] == method) & (t2["unit"] == "openings")].iloc[0]
        ratio = float(row["x design, assessable fleets"])
        out[label] = (float(row["design per uy"]) * ratio, ratio)
    return out


def plot_floor_vs_design(
    floors: list[float], lo_f: float, hi_f: float, cam_rate: float, measured: dict[str, tuple[float, float]]
):
    """C2 figure: the design rates against the label-free floor, in the manuscript's font at column width.

    ``measured``: design-row label -> (measured rate on the fleets that can check it, ratio to the design).
    """
    plt.rcParams.update({"pdf.fonttype": 42, "axes.linewidth": 0.5, "lines.linewidth": 0.8})
    figstyle.apply()
    fig, ax = plt.subplots(figsize=(figstyle.COLUMN_MM / figstyle.MM_PER_INCH, 2.1), layout="constrained")
    # The measured floors are the figure's reference, so large filled dots and a full-size label. Stack dots that
    # would touch (closer than 0.08 decades) so all seven fleets show; x stays exact.
    xs, ys = sorted(floors), []
    for i, x in enumerate(xs):
        near = [ys[j] for j in range(i) if np.log10(x / xs[j]) < 0.08]
        ys.append(max(near) + 0.4 if near else 0.0)
    ax.scatter(xs, ys, s=30, color="k", zorder=3)
    ax.text(lo_f / 1.4, 0, "floor of each fleet", ha="right", va="center", fontsize=figstyle.FS)
    # Blue solid: a design some fleet's floor lies below, so labels can check it; vermillion dashed: below every
    # floor, uncheckable. Colour and line style both differ, so the two read without colour.
    for name, v, yy in (
        ("Prediction rule (Papatheou 2015) 3.65", 3.65, 1),
        ("Peer index (Ali 2026) 3.65", 3.65, 2),
        ("Peer rule (Leloux 2014) 1.10", 1.10, 3),
        ("Cambron (2018) 0.41 (implied)", cam_rate, 4),
        ("COSMO (Rögnvaldsson 2018) 0.1", 0.1, 5),
        ("Skomedal (2021) 0.001", 1.005e-3, 6),
    ):
        checkable = v >= lo_f
        color = figstyle.OKABE["blue"] if checkable else figstyle.OKABE["vermillion"]
        ax.plot([v, v], [yy - 0.35, yy + 0.35], color=color, ls="-" if checkable else (0, (2.5, 1.5)), lw=1.0)
        label = name
        if name in measured:
            rate, ratio = measured[name]
            ax.scatter([rate], [yy], s=14, facecolors="white", edgecolors=color, linewidths=0.8, zorder=3)
            label += f", ran ×{ratio:.2f}"
        # Rows with a measured rate sit at the right edge: label them on their empty left side instead.
        if name in measured:
            ax.text(min(v, measured[name][0]) / 1.25, yy, label, ha="right", va="center", fontsize=figstyle.FS_SMALL)
        else:
            ax.text(v * 1.2, yy, label, va="center", fontsize=figstyle.FS_SMALL)
    ax.set_xscale("log")
    ax.set_yticks([])
    ax.set_xlim(7e-4, 12)
    ax.set_xlabel("false alarms per unit-year")
    figstyle.grid(ax, "x")
    return fig


def redraw_f2() -> None:
    """Redraw ``f2_c2_floor_vs_design.pdf`` from the stored ``summary.json`` and ``t2_c2_design_rates.csv`` only."""
    floor = json.loads((OUT / "summary.json").read_text())["floor"]
    t2 = pd.read_csv(OUT / "t2_c2_design_rates.csv")
    cam_rate = float(t2.loc[t2["method"] == "cambron_ewma", "design per uy"].iloc[0])
    fig = plot_floor_vs_design(
        list(floor["per fleet"].values()), floor["min"], floor["max"], cam_rate, measured_rates(t2)
    )
    fig.savefig(OUT / "f2_c2_floor_vs_design.pdf")
    plt.close(fig)
    print(f"wrote {OUT / 'f2_c2_floor_vs_design.pdf'}")


def save_fig(fig, name, claim, runs, caption=""):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / f"{name}.pdf", bbox_inches=None if name in ("f1_c1_ceiling_vs_band", "f2_c2_floor_vs_design") else "tight"
    )
    plt.close(fig)
    MANIFEST.append(
        {
            "id": name,
            "kind": "figure",
            "claim": claim,
            "files": [f"{name}.pdf"],
            "runs": sorted(set(runs)),
            "caption": caption,
        }
    )


def port_notes(methods):
    out = []
    for m in methods:
        if m in PORT:
            p = PORT[m]
            out.append(f"{LABELS.get(m, m)}: {p[1]} of {p[0]}; main deviation: {p[2]}.")
    return out


def bench_runs():
    return [v for k, v in RUNS.items() if k.startswith("bench_") and k not in ("bench_fixfold", "bench_adt")]


def main():
    dirty = bool(_git("status", "--porcelain", "--", "src", "experiments"))
    if dirty and not os.environ.get("SAFEPROCESS_DEV"):
        raise SystemExit("dirty tree: commit before building the evidence")
    OUT.mkdir(parents=True, exist_ok=True)
    res, R, fold, eps_ep = load_all()
    RUNS["bench_fixfold"] = f"results/bench_fixfold/{sorted((RES / 'bench_fixfold').glob('*'))[-1].name}"
    ix = Index(res, eps_ep, True)
    ix_sep = Index(res, eps_ep, False)
    dead = bf.cannot_alarm(R)
    reps = list(bf.REPS.values())
    summary: dict = {}

    # ===== C3: Holm old vs new =====
    doms = {"wind": WIND, "PV": PV}
    new = holm_new(ix, R, reps, doms)
    new_u = holm_new(ix, R, reps, doms, unit_only=True).rename(
        columns={"diff": "diff u", "ci_lo": "ci_lo u", "ci_hi": "ci_hi u", "p": "p u", "p Holm": "p Holm u"}
    )
    new_s = holm_new(ix_sep, R, reps, doms)[["domain", "a", "b", "diff", "ci_lo", "ci_hi", "p Holm"]].rename(
        columns={"diff": "diff sep", "ci_lo": "ci_lo sep", "ci_hi": "ci_hi sep", "p Holm": "p Holm sep"}
    )
    old = old_holm(R, eps_ep, reps)
    t3 = (
        new.merge(new_u[["domain", "a", "b", "ci_lo u", "ci_hi u", "p Holm u"]], on=["domain", "a", "b"])
        .merge(new_s, on=["domain", "a", "b"], how="left")
        .merge(
            old[["domain", "a", "b", "diff old", "ci_lo old", "ci_hi old", "p Holm old"]],
            on=["domain", "a", "b"],
            how="left",
        )
    )
    t3["sig old"] = t3["p Holm old"] < 0.05
    t3["sig new"] = t3["p Holm"] < 0.05
    t3["conclusion changes"] = t3["sig old"] != t3["sig new"]
    summary["holm_changes"] = t3[t3["conclusion changes"]][
        ["domain", "a", "b", "diff old", "diff", "p Holm old", "p Holm"]
    ].to_dict("records")
    summary["holm_sig"] = {
        d: [
            int(t3[(t3.domain == d)]["sig old"].sum()),
            int(t3[(t3.domain == d)]["sig new"].sum()),
            int(len(t3[t3.domain == d])),
        ]
        for d in doms
    }
    head = [
        ("rule_xy", "amr_fast"),
        ("rule_xy", "fm_frozen"),
        ("ticket_controller", "fm_frozen"),
        ("ticket_controller", "amr_fast"),
        ("rule_xy", "ticket_controller"),
    ]
    h = t3[(t3.domain == "wind")].set_index(["a", "b"])
    rows = []
    for a, b in head:
        r = h.loc[(a, b)] if (a, b) in h.index else h.loc[(b, a)]
        sgn = 1 if (a, b) in h.index else -1
        lo, hi = (r["ci_lo"], r["ci_hi"]) if sgn == 1 else (-r["ci_hi"], -r["ci_lo"])
        olo, ohi = (r["ci_lo old"], r["ci_hi old"]) if sgn == 1 else (-r["ci_hi old"], -r["ci_lo old"])
        rows.append({"pair (A - B)": f"{LABELS.get(a, a)} - {LABELS.get(b, b)}".replace(" (ours)", ""), "diff": f"{sgn * r['diff']:+.3f}",
                     "old CI (units)": f"[{olo:+.3f}, {ohi:+.3f}]", "new CI (unit x month)": f"[{lo:+.3f}, {hi:+.3f}]",
                     "p Holm old / new": f"{r['p Holm old']:.3f} / {r['p Holm']:.3f}"})  # fmt: skip
    notes = (
        [
            "Wind, 4 fleets, matched rate eps = 0.5, recall difference A - B on pooled episodes; Holm over the pairs of 8 class representatives. Old: units resampled, 10000 draws, all cells. New: two-way block bootstrap, 2000 draws, unmatched cells removed (p floor 1/2000, so the smallest Holm p is 0.014)."
        ]
        + port_notes(["rule_xy"])
        + ["amr_fast, ticket_controller, fm_frozen: ours."]
    )
    write_table(
        "t3_c3_wind_holm",
        "C3",
        t3,
        pd.DataFrame(rows),
        notes,
        bench_runs() + [RUNS["bench_fixfold"]],
        "lrrrr",
        "C3 headline pairs on wind, old and new intervals",
    )

    # ===== C3 figure: forest of old vs new =====
    fig, ax = start_fig(2.0)
    ylab = []
    for k, (a, b) in enumerate(head):
        r = h.loc[(a, b)] if (a, b) in h.index else h.loc[(b, a)]
        s = 1 if (a, b) in h.index else -1
        for off, (d, lo, hi, col, lab) in enumerate(
            [
                (r["diff old"], r["ci_lo old"], r["ci_hi old"], "0.55", "old: units, all cells"),
                (r["diff"], r["ci_lo"], r["ci_hi"], "C0", "new: unit x month, matched cells"),
            ]
        ):
            if s == -1:
                d, lo, hi = -d, -hi, -lo
            y = k + (0.14 if off else -0.14)
            ax.plot([lo, hi], [y, y], color=col)
            ax.plot([d], [y], "o", color=col, ms=2.5, label=lab if k == 0 else None)
        ylab.append(f"{a} - {b}".replace("_", r"\_"))
    ax.axvline(0, color="k", lw=0.4)
    ax.set_yticks(range(len(head)), [x.replace(r"\_", "_") for x in ylab])
    ax.invert_yaxis()
    ax.set_xlabel("matched-rate recall difference, wind (eps = 0.5)")
    ax.legend(frameon=False, loc="upper left")
    save_fig(fig, "f3_c3_wind_forest", "C3", bench_runs(), "C3 intervals old vs new")

    # ranking after removal
    rk_rows = []
    scopes = {
        "wind, HoT merged (3 blocks)": [["hot_ho", "hot_design"], ["penmanshiel"], ["kelmarsh"]],
        "PV, 3 fleets": [[f] for f in PV],
        "core 7": [[f] for f in CORE],
    }
    for sc, groups in scopes.items():
        rec, _, okm = bf.pooled_matrices(R, groups)
        base = [c for c in rec.columns if c not in dead and c != "zhao2019" and not rec[c].isna().any()]
        keep = [c for c in base if bool(okm[c].all())]
        for tag, cols in (("old (unmatched cells kept)", base), ("new (unmatched removed)", keep)):
            f = bs.friedman(rec[cols], True)
            mr = pd.Series(f["mean_ranks"]).sort_values()
            rk_rows.append({"scope": sc, "version": tag, "methods": f["k_methods"], "chi2": f["chi2"], "p": f["p_chi2"], "Nemenyi CD": f["cd"], "top 5": "; ".join(f"{k} {v:.1f}" for k, v in mr.head(5).items()), "removed methods": ", ".join(sorted(set(base) - set(cols)))})  # fmt: skip
    rk = pd.DataFrame(rk_rows)
    rk.to_csv(OUT / "ranks_after_removal.csv", index=False)
    MANIFEST.append(
        {
            "id": "ranks_after_removal",
            "kind": "table",
            "claim": "C3",
            "files": ["ranks_after_removal.csv"],
            "runs": sorted(bench_runs()),
            "caption": "Friedman ranks before and after removing unmatched cells",
        }
    )

    # ===== C1 =====
    six = C1_SIX
    f1o, f1l, ceil, f1m = bf.f1_tables(R, res, bs.tiers())
    f1m = f1m.set_index("method")
    c1_full = []
    for scope, fl in (("wind", WIND), ("PV", PV), ("core 7", CORE)):
        msk = fleets_mask(ix, fl)
        for m in six + ["rule_xy"]:
            dn, dm = ix.det(R, m, "nominal", 0.5), ix.det(R, m, "matched", 0.5)
            if m == "rule_xy":
                dn = ix.det(R, "rule_xy", "published", np.nan) if False else dn
            ok = msk & ~np.isnan(dm) & ~np.isnan(dn) if m != "rule_xy" else msk & ~np.isnan(dm)
            if not ok.any():
                continue
            if m == "rule_xy":
                dr = ix.draws([dm], ok)
                lo, hi = percentile_interval(dr[:, 0])
                c1_full.append(
                    {
                        "scope": scope,
                        "method": m,
                        "R nominal": np.nan,
                        "R matched": np.nanmean(dm[ok]),
                        "R matched lo": lo,
                        "R matched hi": hi,
                    }
                )
                continue
            dr = ix.draws([dn, dm], ok)
            nl, nh = percentile_interval(dr[:, 0])
            ml, mh = percentile_interval(dr[:, 1])
            dl, dh = percentile_interval(dr[:, 1] - dr[:, 0])
            sel = R[(R.method == m) & (R["mode"] == "nominal") & (R.eps == 0.5) & R.fleet.isin(fl)]
            spent = sel.n_open.sum() / (0.5 * sel.uy.sum())
            c1_full.append({"scope": scope, "method": m, "cells <= eps (of 28)": int(f1m.loc[m, "<= eps (field, of 28)"]), "spent": spent, "R nominal": np.nanmean(dn[ok]), "R nominal lo": nl, "R nominal hi": nh, "R matched": np.nanmean(dm[ok]), "R matched lo": ml, "R matched hi": mh, "delta": np.nanmean(dm[ok]) - np.nanmean(dn[ok]), "delta lo": dl, "delta hi": dh})  # fmt: skip
    c1 = pd.DataFrame(c1_full)
    w = c1[c1.scope == "wind"]
    show = pd.DataFrame([{"method": LABELS.get(r.method, r.method) if r.method == "rule_xy" else r.method, "<= eps cells": "" if r.method == "rule_xy" else f"{int(r['cells <= eps (of 28)'])}/28",
                          "spent": "" if r.method == "rule_xy" else f"{r.spent:.2f}", "R nominal": "" if r.method == "rule_xy" else fmt_ci(r["R nominal"], r["R nominal lo"], r["R nominal hi"], 2),
                          "R matched": fmt_ci(r["R matched"], r["R matched lo"], r["R matched hi"], 2)} for _, r in w.iterrows()])  # fmt: skip
    write_table(
        "t1_c1_ceiling_holders",
        "C1",
        c1,
        show,
        [
            "Wind (4 fleets), eps = 0.5. spent = nominal openings / (eps x unit-years). R = pooled episode recall with two-way (unit x month) 95 % interval. First six rows: the methods at or under the ceiling eps in all 28 cells (ours: the band and grid); several of them (ticket_controller, stack_fast, fm_fast, fm_library: ours; conformal_peer, farouq_exp: published designs) are ours or approximate ports."
        ]
        + port_notes(["farouq_exp", "rule_xy"]),
        bench_runs(),
        "lrrrr",
        "C1 ceiling holders",
    )

    fig = plot_ceiling_vs_band(ceiling_rows(f1m.reset_index()), ceil)
    save_fig(
        fig,
        "f1_c1_ceiling_vs_band",
        "C1",
        bench_runs(),
        "C1: cells in band and under the ceiling against the Poisson oracle; * = near-blind (recall < 0.05)",
    )
    orc = [poisson_oracle(res[f]["unit_years"], e) for f in CORE for e in EPS]
    summary["oracle"] = {
        "p_band": sum(o["p_band"] for o in orc),
        "p_le_eps": sum(o["p_le_eps"] for o in orc),
        "p_le_12eps": sum(o["p_le_12eps"] for o in orc),
    }
    assert abs(summary["oracle"]["p_band"] - ceil["p_band"]) < 1e-9

    # ===== C2 =====
    cells = {}
    for fl in CORE:
        run = latest_run(f"safeprocess_cells_{fl}")
        cells[fl] = bs.read_result(run)
    floors = {f["fleet"]: f["floor"]["3"] - f["floor_null"]["3"] for f in fold["fleets"] if f["fleet"] in CORE}
    DESIGN = {
        "papatheou_evs": design_rate_per_unit_year(0.01),
        "ali_peer_index": design_rate_per_unit_year(0.01),
        "leloux_pub": design_rate_per_unit_year(0.003),
        "cosmo_pub": 0.1,
        "skomedal_pub": bf.DESIGN["skomedal_pub"][0],
    }
    for k in ("papatheou_evs", "ali_peer_index", "leloux_pub"):
        assert abs(DESIGN[k] - bf.DESIGN[k][0]) < 1e-9
    cam_rate = bf.cambron_implied()["openings_per_uy"]
    # cell rows
    ucode = {}
    for fl in CORE:
        pool = "hot" if fl in HOT else fl
        for u in cells[fl]["units"]:
            ucode.setdefault((pool, u), ix.units[(pool, u)])

    def cell_arrays(method, fleets):
        n_, d_, a_, nd_, uc_, mc_, fl_ = [], [], [], [], [], [], []
        for fl in fleets:
            c = cells[fl]
            pool = "hot" if fl in HOT else fl
            tick = {(t[0], t[1]): t for t in next(m for m in c["methods"] if m["method"] == method)["tickets"]}
            al = {(t[0], t[1]): t[2] for t in next(m for m in c["methods"] if m["method"] == method)["alarm_days"]}
            keys = {(int(e[0]), int(e[1])): e for e in c["exposure"]}
            for k in list(tick) + list(al):
                keys.setdefault(k, [k[0], k[1], 0.0, 0.0])  # a ticket opened in a unit-month without observed days
            for (u, mth), e in keys.items():
                n_.append(tick[(u, mth)][4] if (u, mth) in tick else 0)
                d_.append(e[2] / 365.25)
                a_.append(al.get((u, mth), 0))
                nd_.append(e[3])
                uc_.append(ix.units[(pool, c["units"][u])])
                mc_.append(ix.months[(fl, c["months"][mth])])
                fl_.append(fl)
        return (
            np.array(n_, float),
            np.array(d_),
            np.array(a_, float),
            np.array(nd_, float),
            np.array(uc_),
            np.array(mc_),
            np.array(fl_),
        )

    def rate_ci(method, fleets, per, kind="open"):
        n, d, a, nd, uc, mc, fl = cell_arrays(method, fleets)
        num, den = (n, d) if kind == "open" else (a, nd)
        dr = two_way_ratio(num, den, uc, mc, ix.U, ix.M)[:, 0]
        lo, hi = percentile_interval(dr / per)
        return num.sum() / den.sum() / per, lo / 1.0, hi / 1.0, num.sum() / den.sum()

    c2_rows, c2_show = [], []
    FL = list(CORE)
    for m, nm, per_test in (
        ("papatheou_evs", "Papatheou", 0.01),
        ("ali_peer_index", "Ali (code release)", 0.01),
        ("leloux_pub", "Leloux", 0.003),
    ):
        fleets = [f for f in FL if not (m == "ali_peer_index" and f == "kelmarsh")]
        x, lo, hi, raw = rate_ci(m, fleets, DESIGN[m])
        xa, loa, hia, rawa = rate_ci(m, fleets, per_test, "alarm")
        pf = {f: rate_ci(m, [f], DESIGN[m])[0] for f in fleets}
        assess = [f for f in fleets if DESIGN[m] >= floors[f]]
        xs, los, his, _ = rate_ci(m, assess, DESIGN[m])
        c2_rows.append({"competitor": nm, "method": m, "design per uy": DESIGN[m], "unit": "openings", "x design": x, "lo": lo, "hi": hi, "measured per uy": raw, "fleets": len(fleets), "per-fleet min": min(pf.values()), "per-fleet max": max(pf.values()), "x design, assessable fleets": xs, "assessable lo": los, "assessable hi": his, "n assessable": len(assess)})  # fmt: skip
        c2_rows.append(
            {
                "competitor": nm,
                "method": m,
                "design per uy": DESIGN[m],
                "unit": "alarm days",
                "x design": xa,
                "lo": loa,
                "hi": hia,
                "measured per uy": rawa,
                "fleets": len(fleets),
            }
        )
        if m == "papatheou_evs":
            x3, l3, h3, r3 = rate_ci("papatheou_evs_block30", fleets, DESIGN[m])
            c2_rows.append(
                {
                    "competitor": nm + ", 30-day GEV block",
                    "method": "papatheou_evs_block30",
                    "design per uy": DESIGN[m],
                    "unit": "openings",
                    "x design": x3,
                    "lo": l3,
                    "hi": h3,
                    "measured per uy": r3,
                    "fleets": len(fleets),
                }
            )
    for m, nm in (("cambron_ewma", "Cambron"), ("cosmo_pub", "COSMO"), ("skomedal_pub", "Skomedal")):
        n_, d_, *_ = cell_arrays(m, FL)
        c2_rows.append(
            {
                "competitor": nm,
                "method": m,
                "design per uy": cam_rate if m == "cambron_ewma" else DESIGN[m],
                "unit": "not assessable" if m != "cambron_ewma" else "no published rate",
                "measured per uy": n_.sum() / d_.sum(),
                "fleets": 7,
            }
        )
    c2 = pd.DataFrame(c2_rows)
    for _, r in c2.iterrows():
        if r["unit"] in ("openings", "alarm days"):
            xtxt = fmt_ci(r["x design"], r["lo"], r["hi"], 2)
        else:
            xtxt = "not assessable with these labels" if r["unit"] == "not assessable" else "no published design rate"
        c2_show.append(
            {
                "competitor": r["competitor"] + (" (alarm days)" if r["unit"] == "alarm days" else ""),
                "design / uy": f"{r['design per uy']:.4g}" + ("*" if r["method"] == "cambron_ewma" else ""),
                "measured / uy": f"{r['measured per uy']:.2f}" if r["unit"] != "alarm days" else "",
                "x design": xtxt,
            }
        )
    for _, r in c2[(c2["unit"] == "openings") & (c2["n assessable"] < c2["fleets"])].iterrows():
        c2_show.append(
            {
                "competitor": f"{r['competitor']}, {int(r['n assessable'])} fleets with design >= floor",
                "design / uy": f"{r['design per uy']:.4g}",
                "measured / uy": "",
                "x design": fmt_ci(r["x design, assessable fleets"], r["assessable lo"], r["assessable hi"], 2),
            }
        )
    lo_f, hi_f = min(floors.values()), max(floors.values())
    c2_show.append(
        {
            "competitor": "label-free floor (ours)",
            "design / uy": "",
            "measured / uy": f"{lo_f:.2f}-{hi_f:.2f}",
            "x design": "unlabelled events",
        }
    )
    notes = [
        "Published operating points, 7 core fleets (Ali: 6, Kelmarsh has too few peers), exempt false openings per unit-year over the design rate, 95 % two-way (unit x month) interval. Alarm days: false-alarm day share over the per-test level. COSMO (0.1) and Skomedal (0.001) have design rates below the floor of every core fleet: not assessable with these labels, no multiple reported. *Cambron states no rate; the one shown is implied by its chart (simulated, ours). Ali: code release only (MIT, commit c3c128a). All competitor rows are approximate ports."
    ] + port_notes(["papatheou_evs", "ali_peer_index", "leloux_pub", "cambron_ewma", "cosmo_pub", "skomedal_pub"])
    write_table(
        "t2_c2_design_rates",
        "C2",
        c2,
        pd.DataFrame(c2_show),
        notes,
        [v for k, v in RUNS.items() if k.startswith(("safeprocess_cells", "bench_")) and k not in ("bench_adt",)],
        "lrrr",
        "C2 own design rates",
    )
    # design levels table (renewal formula)
    lv = [
        {
            "eps per uy": e,
            "rule": f"n={n}, m={m}",
            "per-test level": level_for_rate(e, n, m)[0],
            "resolvable": level_for_rate(e, n, m)[1],
        }
        for e in EPS
        for n, m in ((1, 0), (2, 7), (5, 7))
    ]
    pd.DataFrame(lv).to_csv(OUT / "design_levels.csv", index=False)
    MANIFEST.append(
        {
            "id": "design_levels",
            "kind": "table",
            "claim": "C2",
            "files": ["design_levels.csv"],
            "runs": [],
            "caption": "per-test level that gives eps openings per unit-year (renewal formula, src/anomalydetection/scoring.py)",
        }
    )
    # floor cells
    nfl = sum(1 for f in CORE for e in EPS if floors[f] > 1.2 * e)
    summary["floor"] = {"min": lo_f, "max": hi_f, "cells_above_1.2eps": nfl, "per fleet": floors}
    t2 = pd.read_csv(OUT / "t2_c2_design_rates.csv")
    fig = plot_floor_vs_design([floors[f] for f in CORE], lo_f, hi_f, cam_rate, measured_rates(t2))
    save_fig(
        fig,
        "f2_c2_floor_vs_design",
        "C2",
        [RUNS["bench_fixfold"]],
        "C2: design rates against the label-free floor; grey band: floor range; grey line: design below every floor",
    )

    # ===== C4 =====
    adt_run = latest_run("bench_adt")
    adt = bs.read_result(adt_run)
    clean = adt["clean"]
    rows4 = pd.DataFrame(adt["rows"])
    wmask = fleets_mask(ix, WIND)
    c4, c4show = [], []
    rng = np.random.default_rng(SEED)
    sel_m = [
        ("amr_fast", "matched"),
        ("amr_sb", "matched"),
        ("ticket_controller", "matched"),
        ("skomedal", "matched"),
        ("rule_xy", "matched"),
    ]
    for m, mode in sel_m:
        key = f"{m}|{mode}"
        okm = bool(clean.get(key, {}).get("ok", True))
        r1 = rows4[(rows4.method == m) & (rows4["mode"] == mode)].sort_values("delta")
        if not okm or not len(r1):
            continue
        per = np.array([[np.nan if v is None else v for v in lst] for lst in r1.seed_adt], float)  # deltas x strings
        d1 = per[0]
        allv = per.ravel()

        def stat(v):
            vv = v[~np.isnan(v)]
            return vv.mean() if len(vv) else np.nan

        bd1 = np.array([stat(d1[rng.integers(0, len(d1), len(d1))]) for _ in range(N_BOOT)])
        ba = np.array([stat(allv[rng.integers(0, len(allv), len(allv))]) for _ in range(N_BOOT)])
        fn = np.isnan(allv).mean()
        bfn = np.array([np.isnan(allv[rng.integers(0, len(allv), len(allv))]).mean() for _ in range(N_BOOT)])
        dm = {}
        for lab, mk in (("<=2 d", (ix.ep.dur <= 2).to_numpy()), (">=7 d", (ix.ep.dur >= 7).to_numpy())):
            dd = ix.det(R, m, "matched", 0.5)
            ok = wmask & mk & ~np.isnan(dd)
            if ok.any():
                dr = ix.draws([dd], ok)[:, 0]
                lo, hi = percentile_interval(dr)
                dm[lab] = (np.nanmean(dd[ok]), lo, hi, int(ok.sum()))
        c4.append({"method": m, "ADT delta=1": stat(d1), "n detected d=1": int((~np.isnan(d1)).sum()), "ADT1 lo": np.nanpercentile(bd1, 2.5), "ADT1 hi": np.nanpercentile(bd1, 97.5), "ADT all delta": stat(allv), "ADT all lo": np.nanpercentile(ba, 2.5), "ADT all hi": np.nanpercentile(ba, 97.5), "never detected": fn, "fn lo": np.percentile(bfn, 2.5), "fn hi": np.percentile(bfn, 97.5), **{f"recall {k}": v[0] for k, v in dm.items()}, **{f"recall {k} lo": v[1] for k, v in dm.items()}, **{f"recall {k} hi": v[2] for k, v in dm.items()}, **{f"n {k}": v[3] for k, v in dm.items()}})  # fmt: skip
    c4d = pd.DataFrame(c4)
    for _, r in c4d.iterrows():
        c4show.append({"method": LABELS.get(r.method, r.method), "ADT d=1 [d] (n of 10)": fmt_ci(r["ADT delta=1"], r["ADT1 lo"], r["ADT1 hi"], 0) + f" ({r['n detected d=1']})", "ADT all d [d]": fmt_ci(r["ADT all delta"], r["ADT all lo"], r["ADT all hi"], 0),
                       "never": f"{100 * r['never detected']:.0f} %", "recall <=2 d": fmt_ci(r["recall <=2 d"], r["recall <=2 d lo"], r["recall <=2 d hi"], 2), "recall >=7 d": fmt_ci(r["recall >=7 d"], r["recall >=7 d lo"], r["recall >=7 d hi"], 2)})  # fmt: skip
    notes = [
        "ADT: mean days to first alarm over detected injected steps, PVDAQ 9069, matched rate eps = 0.5 (matched cells only), 10 strings at delta = 1 MAD and 100 over all deltas, interval by resampling strings (all faults start on day 366: no calendar dimension). never = share of injected strings not detected in 366 d. Recall by episode length: 4 wind fleets, matched, two-way interval; n-run rules cannot see episodes shorter than their on-delay. Injected faults only for ADT. Ours: amr_fast, amr_sb, ticket_controller."
    ] + port_notes(["skomedal", "rule_xy"])
    write_table(
        "t4_c4_speed_vs_coverage",
        "C4",
        c4d,
        pd.DataFrame(c4show),
        notes,
        [RUNS["bench_adt"]] + bench_runs() + [RUNS["bench_fixfold"]],
        "lrrrrr",
        "C4 speed against coverage",
    )

    # ===== bookkeeping =====
    (OUT / "competitors.json").write_text(json.dumps({"ports": PORT, "dropped": DROPPED}, indent=1) + "\n")
    MANIFEST.append(
        {
            "id": "competitors",
            "kind": "table",
            "claim": "all",
            "files": ["competitors.json"],
            "runs": [],
            "caption": "approximate-port status and main deviation of every competitor; dropped rows with reasons",
        }
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    for e in MANIFEST:
        e["sha256"] = {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest()[:16] for f in e["files"]}
    meta = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(dirty),
        "script": "experiments/safeprocess_summary.py",
        "n_boot": N_BOOT,
        "seed": SEED,
        "figure_width_cm": 8.4,
        "entries": MANIFEST,
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    _ = gzip
    print(json.dumps(summary, indent=1, default=float)[:3000])


if __name__ == "__main__":
    if sys.argv[1:] == ["--redraw-f1"]:
        redraw_f1()
    elif sys.argv[1:] == ["--redraw-f2"]:
        redraw_f2()
    else:
        main()
