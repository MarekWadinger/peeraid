"""Critical-difference diagrams (vector) from ``results/bench/cd_inputs.json`` (written by ``bench_summarise.py``).

Built from the summary only. Mean ranks on the x axis (1 = best), bars join methods whose mean ranks differ by less than
the Nemenyi critical difference. Output: ``results/bench/cd_<metric>_<scope>_<subset>.svg`` and ``.pdf``.

Usage: ``uv run python experiments/bench_figure.py``.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "bench"
OURS = ("amr_fast", "amr_sb", "ticket_controller", "fm_frozen", "stack_fast")
TITLES = {
    "validity": "Rate validity (cells in [0.5, 1.2] x eps)",
    "recall_matched": "Recall at matched rate (eps = 0.5)",
    "recall_matched_alleps": "Recall at matched rate (mean over eps)",
}
SCOPES = {"core7": "7 core fleets", "all10": "all 10 fleets"}


def cd_diagram(ranks: dict[str, float], cd: float, title: str, path: Path, n_fleets: int, p: float) -> None:
    names = list(ranks)
    vals = [ranks[n] for n in names]
    k = len(names)
    lo, hi = 1.0, float(k)
    half = (k + 1) // 2
    height = 2.2 + 0.28 * half
    fig, ax = plt.subplots(figsize=(11.0, height))
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(0, height)
    ax.axis("off")
    y0 = height - 0.9
    ax.plot([lo, hi], [y0, y0], color="black", lw=1)
    for t in range(1, k + 1):
        ax.plot([t, t], [y0, y0 + 0.08], color="black", lw=1)
        ax.text(t, y0 + 0.14, str(t), ha="center", va="bottom", fontsize=8)
    for v in vals:
        ax.plot([v, v], [y0 - 0.06, y0], color="black", lw=0.8)
    # label stems: best half on the left, rest on the right
    for i, (n, v) in enumerate(zip(names, vals, strict=True)):
        left = i < half
        row = i if left else i - half
        y = y0 - 0.45 - 0.28 * row
        xt = lo - 0.2 if left else hi + 0.2
        ax.plot([v, v, xt + (0.15 if left else -0.15)], [y0 - 0.06, y, y], color="gray", lw=0.5)
        ax.text(xt, y, f"{n}  {v:.1f}", ha="right" if left else "left", va="center", fontsize=8,
                fontweight="bold" if n in OURS else "normal")  # fmt: skip
    # CD bar and cliques
    ax.plot([lo, lo + cd], [height - 0.35, height - 0.35], color="black", lw=2)
    ax.text(lo + cd / 2, height - 0.3, f"CD = {cd:.1f}", ha="center", va="bottom", fontsize=8)
    drawn: list[tuple[int, int]] = []
    ybar = y0 - 0.2
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in drawn):
            ax.plot([vals[i] - 0.05, vals[j] + 0.05], [ybar, ybar], color="black", lw=2.5, solid_capstyle="butt")
            drawn.append((i, j))
            ybar -= 0.09
    ax.set_title(f"{title}; N = {n_fleets} fleets, k = {k}, Friedman p = {p:.3g}", fontsize=10)
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = json.loads((OUT / "cd_inputs.json").read_text())
    for key, v in data.items():
        metric, scope, subset = key.split("|")
        ranks = dict(sorted(v["mean_ranks"].items(), key=lambda kv: kv[1]))
        name = f"cd_{metric}_{scope}_{subset}"
        cd_diagram(
            ranks, v["cd"], f"{TITLES[metric]}, {SCOPES[scope]}, {subset}", OUT / name, v["n_fleets"], v["p_chi2"]
        )
        print("wrote", OUT / f"{name}.svg")


if __name__ == "__main__":
    main()
