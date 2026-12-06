"""Render the paper's tables from result CSVs into paper/tables/*.tex (tabular only; captions live in the .tex).

Run from the repo root: ``python paper/tables.py`` (``make journal`` does it). Stdlib only.
"""

import csv
import re
from pathlib import Path

OUT = Path(__file__).parent / "tables"
NAME = {
    "ours": "PeerAID",
    "ours_outage_type": "PeerAID",
    "rule_xy": "Duration rule (Severiano 2026)",
    "peers_leloux": r"Peer rule (Leloux 2014), 2\,d",
    "ali_peer_index": "Peer index (Ali 2026)",
    "papatheou_evs": r"Prediction rule (Papatheou 2015), 0\,d",
    "v2021": "2021 method",
    "hot": "Hill of Towie",
    "penmanshiel": "Penmanshiel",
    "kelmarsh": "Kelmarsh",
    "pooled": "Pooled",
}


def rows(path, **match):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]


def n(v, d=2):
    return "--" if v in ("", None) else f"{float(v):.{d}f}"


def sg(v):
    """Signed, two decimals; three where a non-zero value would print as +-0.00."""
    v = float(v)
    s = f"{v:+.2f}"
    return "0.00" if v == 0 else (f"{v:+.3f}" if s in ("+0.00", "-0.00") else s)


def end(v):
    """Interval end as in the text: a minus sign only when negative."""
    return sg(v).lstrip("+")


def ci(diff, lo, hi):
    """Difference and interval in math mode (true minus signs), as in the tables typed in main.tex."""
    return f"${sg(diff)}$ $[{end(lo)}, {end(hi)}]$" if lo not in ("", None) else f"${sg(diff)}$"


def stack(top, bottom):
    """Two-line header; the phantoms give every column the same line metrics, so the top lines align."""
    return rf"\shortstack{{{top}\vphantom{{g}}\\{bottom}\vphantom{{(}}}}"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


# Matched comparisons only (same false-alarm count): (ours/A column, theirs/B column, difference column).
BOLD_PAIRS = (
    ("Recall PeerAID", "Recall theirs", r"Diff. [95\,\% CI]"),
    ("Recall A", "Recall B", r"A $-$ B [95\,\% CI]"),
)


def bold_winner(header, body):
    """Bold the higher recall of a matched pair when the 95 % interval of the difference excludes zero."""
    for a, b, d in BOLD_PAIRS:
        if not {a, b, d} <= set(header):
            continue
        ia, ib, idx = header.index(a), header.index(b), header.index(d)
        for r in body:
            m = re.fullmatch(r"\$\S+\$ \$\[(-?[\d.]+), (-?[\d.]+)\]\$", r[idx])
            if not m:
                continue
            lo, hi = float(m[1]), float(m[2])
            win = ia if lo > 0 else ib if hi < 0 else None
            if win is not None:
                r[win] = rf"\textbf{{{r[win]}}}"
    return body


def ditto(body, k):
    """Blank a label in the first k columns when it and every label left of it repeat the row above."""
    prev = [None] * k
    for r in body:
        cur, same = r[:k], True
        for j in range(k):
            same = same and cur[j] == prev[j]
            if same:
                r[j] = ""
        prev = cur
    return body


def bold_best_per_fleet(body):
    """Bold the best value per fleet in each metric column, ties included, in place.

    Columns 2-5 are FA (lowest), recall and precision (highest) and delay "median/P90" (lowest median, then P90).
    """
    key = {
        2: lambda v: float(v),
        3: lambda v: -float(v),
        4: lambda v: -float(v),
        5: lambda v: tuple(float(x) for x in v.split("/")),
    }
    for fleet in dict.fromkeys(r[0] for r in body):
        group = [r for r in body if r[0] == fleet]
        for col, k in key.items():
            best = min(k(r[col]) for r in group)
            for r in group:
                if k(r[col]) == best:
                    r[col] = rf"\textbf{{{r[col]}}}"


def write(name, header, body, repeat_cols=0, cols=None, group_rules=False):
    body = ditto(bold_winner(header, [list(r) for r in body]), repeat_cols)
    left = 2
    if header[1] == "":  # one label column: drop the empty second column
        header, body, left = [header[0], *header[2:]], [[r[0], *r[2:]] for r in body], 1
    cols = cols or "l" * left + "r" * (len(header) - left)
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(body):
        if group_rules and i and r[0]:  # a new first label opens a group, with a rule thinner than the header's
            lines.append(rf"\cmidrule{{1-{len(header)}}}")
        lines.append(" & ".join(esc(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def main():
    OUT.mkdir(exist_ok=True)
    fa, rec, prec, dly = "FA/turbine-yr", "Recall", "Precision", "Delay med/P90 [d]"

    # final method (option A) and competitors, each at its published setting, wind
    pub_rows = [
        r
        for r in rows("results/split_baselines/wind.csv", variant="D_split", mode="published")
        if r["method"] == "ours_outage_type" or r["method"] == r["vs"]
    ]
    pub_label = dict(NAME, peers_leloux=r"Peer rule (Leloux 2014), 2\,d variant")
    per_test = {r["scope"]: r for r in rows("results/review/M2_leloux_pub_published.csv")}  # round-5 analysis M2
    body = []
    for r in pub_rows:
        if r["method"] == "peers_leloux" and r["scope"] in per_test:  # published per-test rule, before its variant
            t = per_test[r["scope"]]
            body.append(
                [
                    NAME[r["scope"]],
                    r"Peer rule (Leloux 2014), 0\,d, published",
                    n(t["fa_per_unit_year"]),
                    n(t["recall"]),
                    n(t["precision"]),
                    f"{float(t['delay_median']):g}/{float(t['delay_p90']):g}",
                ]
            )
        body.append(
            [
                NAME[r["scope"]],
                pub_label[r["method"]],
                n(r["fa_per_unit_year"]),
                n(r["recall"]),
                n(r["precision"]),
                f"{float(r['delay_median']):g}/{float(r['delay_p90']):g}",
            ]
        )
    # the prediction rule at its published setting (review_wind_k), before the 2021 method of each farm
    pred = {r["scope"]: r for r in rows("results/review/K_prediction_published.csv")}
    for i in [i for i, b in enumerate(body) if b[1] == NAME["v2021"]][::-1]:
        t = pred[[k for k, v in NAME.items() if v == body[i][0]][0]]
        body.insert(
            i,
            [body[i][0], NAME["papatheou_evs"], n(t["fa_per_unit_year"]), n(t["recall"]), n(t["precision"]),
             f"{float(t['delay_median']):g}/{float(t['delay_p90']):g}"],
        )  # fmt: skip
    body = [b for b in body if b[1] != NAME["v2021"]]  # the 2021 method is not reported
    bold_best_per_fleet(body)
    write("wind_published_final", ["Fleet", "Method", fa, rec, prec, dly], body, repeat_cols=1, group_rules=True)

    # workload facts of the outage alarm at its stated cut, per farm (review analyses E)
    farm = dict(NAME, hot2025_withheld="Hill of Towie 2025 (withheld)")
    write(
        "budget",
        [
            "Fleet",
            "",
            stack("Alarms", "(/turbine-yr)"),
            stack("False, raw", "(/turbine-yr)"),
            stack("False, exempt", "(/turbine-yr)"),
            "Precision",
            stack("Labelled faults", "(/turbine-yr)"),
            stack("Exempt share", "(of raw false)"),
            stack("Alarms", "(/farm-week)"),
        ],
        [
            [
                farm[r["fleet"]],
                "",
                n(r["outage_openings_per_turbine_year"]),
                n(r["outage_false_raw_per_turbine_year"]),
                n(r["outage_false_exempt_per_turbine_year"]),
                n(r["outage_precision"]),
                n(r["labelled_episodes_per_turbine_year"]),
                n(r["share_raw_false_removed_by_exemption"]),
                n(r["outage_openings_per_farm_week"]),
            ]
            for r in rows("results/review/E_workload.csv")
        ],
    )

    # on-delay ablation (review analyses B): pooled wind, each pair at the same false-alarm count
    trig = {
        "ours_1d": ("PeerAID", r"0\,d"),
        "ours_3d": ("PeerAID", r"2\,d"),
        "rule_xy": ("Duration rule (Severiano 2026)", r"2\,d"),
        "rule_xy_1d": ("Duration rule (Severiano 2026)", r"0\,d"),
        "peers_leloux": ("Peer rule (Leloux 2014)", r"2\,d"),
        "leloux_pub": ("Peer rule (Leloux 2014)", r"0\,d"),
    }
    keep = [
        "ref ours_1d vs rule_xy published (as split_baselines)",
        "ref ours_1d vs Leloux published",
        "B1 ours_1d vs rule_xy with major rule at 1 day",
        "B1 ours_1d vs Leloux n=1 (leloux_pub)",
        "B2 ours_3d vs rule_xy published (3-day major)",
        "B2 ours_3d vs Leloux published (n=3)",
        "B cost: ours_3d minus ours_1d at the target of rule_xy",
    ]
    od = {(r["pair"], r["bin"]): r for r in rows("results/review/B_on_delay.csv", scope="pooled")}
    cost = "B cost: ours_3d minus ours_1d at the target of rule_xy"
    body = []
    for k, stops in [*((k, "all") for k in keep), (cost, "2"), (cost, "3-6"), (cost, ">=7")]:
        r = od[k, stops]
        a, b = (x.split("|")[0].split(":")[-1] for x in (r["a"], r["b"]))
        (na, ta), (nb, tb) = trig[a], trig[b]
        ra, rb, d = r["recall_a"], r["recall_b"], (r["diff_a_minus_b"], r["diff_lo"], r["diff_hi"])
        if k == cost:  # shown as one day minus three days, the sign used in the text
            (na, ta), (nb, tb), ra, rb = (nb, tb), (na, ta), rb, ra
            d = (-float(d[0]), -float(d[2]), -float(d[1]))
        body.append(
            [
                f"{na}, {ta}",
                f"{nb}, {tb}",
                n(r["false_per_unit_year_a"]),
                n(ra),
                n(rb),
                ci(*d),
                "all (Pen., Kel.)"
                if k == "ref ours_1d vs Leloux published"
                else {"all": "all", "2": r"2 cal.\ d", "3-6": r"3--6 cal.\ d", ">=7": r"$\ge$7 cal.\ d"}[stops],
                r["n_faults"].split(".")[0],
            ]
        )
    # same pair at every symmetric budget (review 26 R1), right after its row at the duration rule's count
    budget = {"false0.5": "0.5", "false1.0": "1.0", "false2.2": "2.2", "false3.3": "3.3",
              "open1.0": "1 alarm", "open2.0": "2 alarms", "open4.0": "4 alarms"}  # fmt: skip
    sym = {r["mode"]: r for r in rows("results/review26/R1_differences.csv", scope="pooled", a="ours_1d", b="ours_3d")}
    body[7:7] = [
        [r"PeerAID, 0\,d", r"PeerAID, 2\,d", label, n(r["recall_a"]), n(r["recall_b"]),
         ci(r["diff_a_minus_b"], r["diff_lo"], r["diff_hi"]), "all", r["n_faults"].split(".")[0]]
        for mode, label in budget.items()
        for r in [sym[mode]]
    ]  # fmt: skip
    # same pair by deficit days, valid stop days below the 3-day variant's matched cut (round-5 analysis M1)
    for r in rows("results/review/M1_deficit_day_bins.csv", scope="pooled", bin_kind="deficit_days_c3"):
        body.append(
            [
                r"PeerAID, 0\,d",
                r"PeerAID, 2\,d",
                body[-1][2],
                n(r["recall_1d"]),
                n(r["recall_3d"]),
                ci(r["diff_1d_minus_3d"], r["diff_lo"], r["diff_hi"]),
                {"0-1": r"0--1 def.\ d", "2": r"2 def.\ d", ">=3": r"$\ge$3 def.\ d"}[r["bin"]],
                r["n_faults"],
            ]
        )
    # Keys left of the rule (what is compared, on which stops, at which count), results right of it.
    order = [0, 1, 6, 7, 2, 3, 4, 5]
    write(
        "ondelay",
        [
            "A (on-delay)",
            "B (on-delay)",
            "Stops",
            "Number",
            "Matched at",
            "Recall A",
            "Recall B",
            r"A $-$ B [95\,\% CI]",
        ],
        [[r[i] for i in order] for r in body],
        repeat_cols=2,
        cols="lllrr|rrr",
        group_rules=True,
    )

    write(
        "withheld",
        ["Competitor", "", "Matchable", "Recall PeerAID", "Recall theirs", r"Diff. [95\,\% CI]", "Holm $p$"],
        [
            [
                NAME[r["competitor"]],
                "",
                "yes" if r["matchable"] == "True" else "no",
                *(
                    [
                        n(r["recall_ours_matched"]),
                        n(r["recall_competitor"]),
                        ci(r["diff"], r["ci_lo"], r["ci_hi"]),
                        n(r["p_holm"], 3),
                    ]
                    if r["matchable"] == "True"
                    else ["--", n(r["recall_competitor"]), "--", "--"]
                ),
            ]
            for r in rows("results/withheld_hot2025/summary.csv")
            if r["competitor"] != "v2021"
        ],
    )

    # Post hoc: the symmetric design on the withheld year, at the paper's two fixed points.
    res = "results/withheld_symmetric/"
    sym = {
        "ours_1d": r"PeerAID, 0\,d",
        "ours_3d": r"PeerAID, 2\,d",
        "leloux_pub": r"Peer rule (Leloux 2014), 0\,d",
        "papatheou_port": r"Prediction rule (Papatheou 2015), 0\,d",
        "rule_xy": "Duration rule (Severiano 2026)",
    }

    def sym_cells(mode, method):
        (r,) = rows(res + "W1_pooled_recall.csv", mode=mode, method=method)
        recall = f"{n(r['recall_a'])} $[{n(r['recall_a_lo'])}, {n(r['recall_a_hi'])}]$"
        if method == "ours_1d":
            return [recall, "--"]
        (d,) = rows(res + "W1_differences.csv", mode=mode, a="ours_1d", b=method)
        return [recall, ci(d["diff_a_minus_b"], d["diff_lo"], d["diff_hi"])]

    write(
        "withheld_symmetric",
        [
            "Method",
            "",
            stack("2 alarms", r"Recall [95\,\% CI]"),
            stack("2 alarms", r"PeerAID, 0\,d $-$ method"),
            stack("2.2 false alarms", r"Recall [95\,\% CI]"),
            stack("2.2 false alarms", r"PeerAID, 0\,d $-$ method"),
        ],
        [[label, "", *sym_cells("open2.0", m), *sym_cells("false2.2", m)] for m, label in sym.items()],
    )


if __name__ == "__main__":
    main()
