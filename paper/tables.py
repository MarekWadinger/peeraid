"""Render the paper's tables from result CSVs into paper/tables/*.tex (tabular only; captions live in the .tex).

Run from the repo root: ``python paper/tables.py`` (``make paper`` does it). Stdlib only.
"""

import csv
from pathlib import Path

OUT = Path(__file__).parent / "tables"
NAME = {
    "simple": "Simple rule (ours)",
    "simple (this run)": "Simple rule (ours)",
    "ours": "Ours",
    "ours_outage_type": "Outage alarm (ours)",
    "rule_xy": "Severiano-style",
    "rule_xy (stored)": "Severiano-style",
    "peers_leloux": "Leloux-type",
    "leloux_pub (stored)": "Leloux-type",
    "ali_peer_index": "Ali peer index",
    "v2021": "2021 method",
    "v2021 (this run)": "2021 method",
    "AE NBM, EnergyFaultDetector 43ee4a2 (stored, 5 seeds)": "CARE autoencoder",
    "hot": "Hill of Towie",
    "penmanshiel": "Penmanshiel",
    "kelmarsh": "Kelmarsh",
    "pooled": "Pooled",
    "9069": "PVDAQ 9069",
    "7333": "PVDAQ 7333",
    "9069,7333": "both",
}


def rows(path, **match):
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in match.items())]


OPTION_A = {"variant": "D_split", "mode": "matched"}  # frozen method: outage on rolling, persistent on frozen baseline


def n(v, d=2):
    return "--" if v in ("", None) else f"{float(v):.{d}f}"


def ci(diff, lo, hi):
    return f"{float(diff):+.2f} [{float(lo):+.2f}, {float(hi):+.2f}]" if lo not in ("", None) else f"{float(diff):+.2f}"


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def write(name, header, body):
    left = 2
    if header[1] == "":  # one label column: drop the empty second column
        header, body, left = [header[0], *header[2:]], [[r[0], *r[2:]] for r in body], 1
    cols = "l" * left + "r" * (len(header) - left)
    lines = [rf"\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(c) for c in r) + r" \\" for r in body]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def main():
    OUT.mkdir(exist_ok=True)
    fa, rec, prec, dly = "FA/unit-yr", "Recall", "Precision", "Delay med/P90 [d]"

    write(
        "wind_published",
        ["Fleet", "Method", fa, rec, prec, dly],
        [
            [
                NAME[r["fleet"]],
                NAME[r["method"]],
                n(r["fa_per_unit_year"]),
                n(r["recall"]),
                n(r["precision"]),
                f"{float(r['delay_median']):g}/{float(r['delay_p90']):g}",
            ]
            for r in rows("results/v6/wind_published.csv")
        ],
    )

    write(
        "wind_matched_combined",
        ["Competitor", "Fleet", "Recall ours", "Recall theirs", "Diff. [95\\% CI]", "Holm $p$"],
        [
            [
                NAME[r["competitor"]],
                NAME[r["scope"]],
                n(r["recall_ours"]),
                n(r["recall_competitor"]),
                ci(r["diff"], r["lo"], r["hi"]),
                n(r["p_holm"], 3),
            ]
            for r in rows("results/v6/wind_matched.csv")
        ],
    )

    ow = rows("results/split_baselines/wind.csv", **OPTION_A)
    ours = {(r["scope"], r["vs"]): r for r in ow if r["method"] == "ours_outage_type"}
    write(
        "wind_matched_outage",
        ["Competitor", "Fleet", fa, "Recall ours", "Recall theirs", "Diff. [95\\% CI]"],
        [
            [
                NAME[r["vs"]],
                NAME[r["scope"]],
                n(r["fa_per_unit_year"]),
                n(ours[r["scope"], r["vs"]]["recall"]),
                n(r["recall"]),
                ci(r["diff_recall_ours_minus_comp"], r["ci_lo"], r["ci_hi"]),
            ]
            for r in ow
            if r["method"] != "ours_outage_type" and (r["scope"], r["vs"]) in ours
        ],
    )

    pt = rows("results/split_baselines/pv.csv", **OPTION_A)
    ours = {(r["type"], r["vs"]): r for r in pt if r["method"] == "ours"}
    write(
        "pv_types_matched",
        ["Alarm", "Competitor", fa, "Recall ours", "Recall theirs", "Diff. [95\\% CI]"],
        [
            [
                r["type"],
                NAME[r["vs"]],
                n(r["fa_per_unit_year"]),
                n(ours[r["type"], r["vs"]]["recall"]),
                n(r["recall"]),
                ci(*(ours[r["type"], r["vs"]][k] for k in ("recall_diff", "recall_diff_lo", "recall_diff_hi"))),
            ]
            for r in pt
            if r["method"] != "ours"
        ],
    )

    write(
        "pv_matched_combined",
        ["Competitor", "Fault", "Recall theirs", "Recall ours", "Diff. (sd)"],
        [
            [
                NAME[r["competitor"]],
                r["kind"],
                n(r["recall_competitor"]),
                n(r["recall_ours"]),
                f"{float(r['diff']):+.2f} ({n(r['diff_sd'])})",
            ]
            for r in rows("results/v6/pv_matched.csv")
        ],
    )

    keep = [
        "simple (this run)",
        "v2021 (this run)",
        "leloux_pub (stored)",
        "rule_xy (stored)",
        "AE NBM, EnergyFaultDetector 43ee4a2 (stored, 5 seeds)",
    ]
    care = {r["method"]: r for r in rows("results/v6/care.csv") if r["subset"] == "all95"}
    write(
        "care",
        ["Method", "", "CARE score", "95\\% CI", "Anomalies found", "Normal alarmed"],
        [
            [
                NAME[m],
                "",
                n(care[m]["score"], 3),
                f"{n(care[m]['lo'], 3)}--{n(care[m]['hi'], 3)}",
                n(care[m]["detected_anomaly"], 1),
                n(care[m]["alarmed_normal"], 1),
            ]
            for m in keep
        ],
    )

    write(
        "case",
        [
            "Method",
            "",
            r"\shortstack{Openings\\(/unit-yr)}",
            r"\shortstack{Modules\\alarmed}",
            r"\shortstack{1.6.7 first\\alarm}",
            r"\shortstack{1.6.7 alarm\\days (rank)}",
        ],
        [
            [
                NAME[r["method"]],
                "",
                f"{r['n_open']} ({n(r['per_unit_year'])})",
                r["modules_alarmed"],
                r["first_alarm_1_6_7"],
                f"{r['alarm_days_1_6_7']} ({r['rank_alarm_days_1_6_7']})",
            ]
            for r in rows("results/v6/case.csv")
        ],
    )

    # final method (option A) and competitors, each at its published setting, wind
    pub_rows = [
        r
        for r in rows("results/split_baselines/wind.csv", variant="D_split", mode="published")
        if r["method"] == "ours_outage_type" or r["method"] == r["vs"]
    ]
    write(
        "wind_published_final",
        ["Fleet", "Method", fa, rec, prec, dly],
        [
            [
                NAME[r["scope"]],
                NAME[r["method"]],
                n(r["fa_per_unit_year"]),
                n(r["recall"]),
                n(r["precision"]),
                f"{float(r['delay_median']):g}/{float(r['delay_p90']):g}",
            ]
            for r in pub_rows
        ],
    )

    ours_pub = {"method": "ours_outage_type", "vs": "all", "mode": "published"}
    frozen = {r["scope"]: r for r in rows("results/split_baselines/wind.csv", variant="A_frozen", **ours_pub)}
    write(
        "budget",
        ["Fleet", "", "False outage /unit-yr, frozen", "Option A", "Recall, option A"],
        [
            [NAME[r["scope"]], "", n(frozen[r["scope"]]["fa_per_unit_year"]), n(r["fa_per_unit_year"]), n(r["recall"])]
            for r in rows("results/split_baselines/wind.csv", variant="D_split", **ours_pub)
        ],
    )

    # ESWA 2024 reference row (post-hoc, pre-stated): published two-sided flag, matched against our outage alarm
    ew = "results/eswa2024_reference/"
    pub = {r["scope"]: r for r in rows(ew + "wind_published.csv", method="safeband")}
    write(
        "eswa_wind",
        ["Fleet", "", "ESWA FA/unit-yr", "ESWA recall", "Ours, same count", "Diff. [95\\% CI]"],
        [
            [
                NAME[r["scope"]],
                "",
                n(pub[r["scope"]]["fa_per_unit_year"]),
                n(r["recall"]),
                n(r["recall"] and float(r["recall"]) + float(r["diff_recall_ours_minus_comp"])),
                ci(r["diff_recall_ours_minus_comp"], r["ci_lo"], r["ci_hi"]),
            ]
            for r in rows(ew + "wind_matched.csv", vs="safeband", method="safeband")
        ],
    )
    pv = rows(ew + "pv_published.csv", vs="safeband")
    ours = {r["type"]: r for r in pv if r["method"] == "ours"}
    write(
        "eswa_pv",
        [
            "Fault",
            "",
            r"\shortstack{ESWA\\recall}",
            r"\shortstack{ESWA\\FA/unit-yr}",
            r"\shortstack{Ours\\recall}",
            r"\shortstack{Ours\\FA/unit-yr}",
            "Diff. [95\\% CI]",
        ],
        [
            [
                r["kind"],
                "",
                n(r["recall"]),
                n(r["fa_per_unit_year"]),
                n(ours[r["type"]]["recall"]),
                n(ours[r["type"]]["fa_per_unit_year"]),
                ci(*(ours[r["type"]][k] for k in ("recall_diff", "recall_diff_lo", "recall_diff_hi"))),
            ]
            for r in pv
            if r["method"] == "safeband"
        ],
    )

    # on-delay ablation (review analyses B): pooled wind, each pair at the same false-alarm count
    trig = {
        "ours_1d": ("Ours", "1 d"),
        "ours_3d": ("Ours", "3 d"),
        "rule_xy": ("Duration rule", "3 d"),
        "rule_xy_1d": ("Duration rule", "1 d"),
        "peers_leloux": ("Peer rule (Leloux)", "3 d"),
        "leloux_pub": ("Peer rule (Leloux)", "1 d"),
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
    od = {r["pair"]: r for r in rows("results/review/B_on_delay.csv", scope="pooled", bin="all")}
    body = []
    for k in keep:
        r = od[k]
        a, b = (x.split("|")[0].split(":")[-1] for x in (r["a"], r["b"]))
        (na, ta), (nb, tb) = trig[a], trig[b]
        body.append(
            [
                f"{na}, {ta}",
                f"{nb}, {tb}",
                n(r["false_per_unit_year_a"]),
                n(r["recall_a"]),
                n(r["recall_b"]),
                ci(r["diff_a_minus_b"], r["diff_lo"], r["diff_hi"]),
                r["n_faults"].split(".")[0],
            ]
        )
    write(
        "ondelay",
        ["A (trigger)", "B (trigger)", "FA/turbine-yr", "Recall A", "Recall B", "A $-$ B [95\\% CI]", "Faults"],
        body,
    )

    write(
        "withheld",
        ["Competitor", "", "Matchable", "Recall ours", "Recall theirs", "Diff. [95\\% CI]", "Holm $p$"],
        [
            [
                NAME[r["competitor"]],
                "",
                "yes" if r["matchable"] == "True" else "no",
                n(r["recall_ours_matched"]),
                n(r["recall_competitor"]),
                ci(r["diff"], r["ci_lo"], r["ci_hi"]),
                n(r["p_holm"], 3),
            ]
            for r in rows("results/withheld_hot2025/summary.csv")
        ],
    )

    write(
        "diag",
        ["Fleet", "", "Faults", "Recall combined", "Recall outage alarm", "Days under combined alarm"],
        [
            [
                NAME[r["fleet"]],
                "",
                r["n_episodes"],
                n(r["recall_combined"]),
                n(r["recall_outage_type"]),
                n(r["combined_state_share_of_unit_days"]),
            ]
            for r in rows("results/types/diag.csv")
        ],
    )


if __name__ == "__main__":
    main()
