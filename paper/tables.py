"""Render the paper's tables from result CSVs into paper/tables/*.tex (tabular only; captions live in the .tex).

Run from the repo root: ``python paper/tables.py`` (``make paper`` and ``make journal`` do it). Stdlib only.
"""

import csv
import re
from pathlib import Path

OUT = Path(__file__).parent / "tables"
NAME = {
    "simple": "Ours, combined rule",
    "simple (this run)": "Ours, combined rule",
    "ours": "Ours",
    "ours_outage_type": "Outage alarm (ours)",
    "rule_xy": "Duration rule",
    "rule_xy (stored)": "Duration rule",
    "peers_leloux": "Peer rule (Leloux), 3 d",
    "leloux_pub (stored)": "Peer rule (Leloux), 1 d",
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


# final method: outage on the rolling, lasting loss on the protected baseline
OPTION_A = {"variant": "D_split", "mode": "matched"}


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
    return f"{sg(diff)} [{end(lo)}, {end(hi)}]" if lo not in ("", None) else sg(diff)


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


# Matched comparisons only (same false-alarm count): (ours/A column, theirs/B column, difference column).
BOLD_PAIRS = (
    ("Recall ours", "Recall theirs", "Diff. [95\\% CI]"),
    ("Recall A", "Recall B", "A $-$ B [95\\% CI]"),
    ("Ours, same count", "ESWA recall", "Diff. [95\\% CI]"),
)


def bold_winner(header, body):
    """Bold the higher recall of a matched pair when the 95 % interval of the difference excludes zero."""
    for a, b, d in BOLD_PAIRS:
        if not {a, b, d} <= set(header):
            continue
        ia, ib, idx = header.index(a), header.index(b), header.index(d)
        for r in body:
            m = re.fullmatch(r"\S+ \[(-?[\d.]+), (-?[\d.]+)\]", r[idx])
            if not m:
                continue
            lo, hi = float(m[1]), float(m[2])
            win = ia if lo > 0 else ib if hi < 0 else None
            if win is not None:
                r[win] = rf"\textbf{{{r[win]}}}"
    return body


def write(name, header, body):
    body = bold_winner(header, [list(r) for r in body])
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
    vs_label = {"peers_leloux": "Peer rule (Leloux), 3 d, our reading", "rule_xy": "Duration rule, 3 d"}
    body = [
        [
            "Peer rule (Leloux), 1 d, published",
            NAME[r["scope"]],
            n(r["false_per_unit_year_a"]),
            n(r["recall_a"]),
            n(r["recall_b"]),
            ci(r["diff_a_minus_b"], r["diff_lo"], r["diff_hi"]),
        ]
        for r in rows("results/review/B_on_delay.csv", pair="B1 ours_1d vs Leloux n=1 (leloux_pub)", bin="all")
    ]
    body += [
        [
            vs_label.get(r["vs"], NAME[r["vs"]]),
            NAME[r["scope"]],
            n(r["fa_per_unit_year"]),
            n(ours[r["scope"], r["vs"]]["recall"]),
            n(r["recall"]),
            ci(r["diff_recall_ours_minus_comp"], r["ci_lo"], r["ci_hi"]),
        ]
        for r in ow
        if r["method"] != "ours_outage_type" and (r["scope"], r["vs"]) in ours
    ]
    for row in body:  # the stored pooled row of the three-day peer reading covers the two farms where it was matched
        if row[0] == vs_label["peers_leloux"] and row[1] == NAME["pooled"]:
            row[1] = "Penmanshiel + Kelmarsh"
    body += [  # Hill of Towie matched after widening the bisection range (review9 F3), and all three farms pooled
        [
            vs_label["peers_leloux"] + "$^{*}$",
            NAME[r["scope"]],
            n(r["false_per_unit_year_a"]),
            n(r["recall_a"]),
            n(r["recall_b"]),
            ci(r["diff_a_minus_b"], r["diff_lo"], r["diff_hi"]),
        ]
        for r in rows("results/review9/F3_low_budget_pooled.csv", set="all three farms", bin="all")
        if r["scope"] in ("hot", "pooled")
    ]
    write(
        "wind_matched_outage",
        ["Competitor (trigger)", "Fleet", fa, "Recall ours", "Recall theirs", "Diff. [95\\% CI]"],
        body,
    )

    # PV at matched counts, wind credit rule (a new opening is required): review analyses F
    write(
        "pv_types_matched",
        ["Fault", "Competitor", "Recall ours", "Recall theirs", "Diff. [95\\% CI]"],
        [
            [
                r["kind"],
                NAME[r["vs"]],
                n(r["recall_ours_matched"]),
                n(r["recall_competitor"]),
                ci(r["diff"], r["diff_lo"], r["diff_hi"]),
            ]
            for r in rows("results/review/F_pv_credit.csv", credit_rule="new opening required (wind rule)")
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
        "optA_union (this run)",
        "optA_outage (this run)",
        "simple (this run)",
        "v2021 (this run)",
        "leloux_pub (stored)",
        "rule_xy (stored)",
        "AE NBM, EnergyFaultDetector 43ee4a2 (stored, 5 seeds)",
    ]
    care = {r["method"]: r for r in rows("results/review/J_care.csv") if r["subset"] == "all95"}
    care_name = dict(
        NAME,
        **{
            "optA_union (this run)": "Ours, final (outage or lasting loss)",
            "optA_outage (this run)": "Ours, final, outage alarm only",
        },
    )
    body = [
        [
            care_name[m],
            "",
            n(care[m]["score"], 3),
            f"{n(care[m]['lo'], 3)}--{n(care[m]['hi'], 3)}",
            f"{float(care[m]['detected_anomaly']):g}",
            f"{float(care[m]['alarmed_normal']):g}",
        ]
        for m in keep
    ]
    # random baseline, EFD harness, 5 seeds: research/results/care_native.md (table of section 'native protocol')
    body.append(["Random (5 seeds)", "", "0.513", "0.494--0.532", "11.4", "10"])
    write("care", ["Method", "", "CARE score", "95\\% CI", "Anomalies found", "Normal alarmed"], body)

    case_name = dict(NAME, ours="Ours, final", ours_unfolded="Ours, final, folded alarms kept")
    write(
        "case",
        [
            "Method",
            "",
            r"\shortstack{Notifications,\\count (/unit-yr)}",
            r"\shortstack{Modules\\alarmed}",
            r"\shortstack{1.6.7 first\\alarm}",
            r"\shortstack{1.6.7 alarm\\days (rank)}",
        ],
        [
            [
                case_name[r["method"]],
                "",
                f"{r['openings']} ({n(r['openings_per_unit_year'])})",
                r["modules_alarmed"],
                r["m167_first_alarm"],
                f"{r['m167_alarm_days']} ({r['m167_rank_alarm_days']}"
                + (f", {r['m167_ties']} tied)" if r["m167_ties"] != "1" else ")"),
            ]
            for r in rows("results/journal_extras/case_final.csv")
        ],
    )

    # final method (option A) and competitors, each at its published setting, wind
    pub_rows = [
        r
        for r in rows("results/split_baselines/wind.csv", variant="D_split", mode="published")
        if r["method"] == "ours_outage_type" or r["method"] == r["vs"]
    ]
    pub_label = dict(NAME, peers_leloux="Peer rule (Leloux), 3 d, our reading")
    per_test = {r["scope"]: r for r in rows("results/review/M2_leloux_pub_published.csv")}  # round-5 analysis M2
    body = []
    for r in pub_rows:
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
        if r["method"] == "peers_leloux" and r["scope"] in per_test:  # published per-test rule after our reading
            t = per_test[r["scope"]]
            body.append(
                [
                    NAME[r["scope"]],
                    "Peer rule (Leloux), 1 d, published",
                    n(t["fa_per_unit_year"]),
                    n(t["recall"]),
                    n(t["precision"]),
                    f"{float(t['delay_median']):g}/{float(t['delay_p90']):g}",
                ]
            )
    write("wind_published_final", ["Fleet", "Method", fa, rec, prec, dly], body)

    # workload facts of the outage alarm at its stated cut, per farm (review analyses E)
    farm = dict(NAME, hot2025_withheld="Hill of Towie 2025 (withheld)")
    write(
        "budget",
        [
            "Fleet",
            "",
            r"\shortstack{Openings\\(/turbine-yr)}",
            r"\shortstack{False, raw\\(/turbine-yr)}",
            r"\shortstack{False, exempt\\(/turbine-yr)}",
            "Precision",
            r"\shortstack{Labelled faults\\(/turbine-yr)}",
            r"\shortstack{Exempt share\\(of raw false)}",
            r"\shortstack{Openings\\(/farm-week)}",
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

    # load of every output of the final method at its stated settings, wind (round-4 analysis L9)
    write(
        "outputs",
        [
            "Fleet",
            "",
            r"\shortstack{Outage openings\\(/turbine-yr)}",
            r"\shortstack{Lasting-loss openings\\(/turbine-yr)}",
            r"\shortstack{Data alarms\\(/turbine-yr)}",
            r"\shortstack{Report lines\\(/turbine-yr)}",
            r"\shortstack{Fleet-wide events\\(/farm-yr)}",
        ],
        [
            [
                farm.get(r["fleet"], "Hill of Towie 2025 (withheld)"),
                "",
                n(r["outage_openings_per_ty"]),
                n(r["persistent_openings_per_ty"]),
                n(r["data_alarms_per_ty"]),
                n(r["slow_loss_lines_per_ty"]),
                n(r["events_per_farm_year"]),
            ]
            for r in rows("results/review/L9_workload.csv")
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
    # PV: recall under the wind credit rule (new opening required; round-4 L5), alarm rates at published settings
    pv = {(r["method"], r["type"]): r for r in rows(ew + "pv_published.csv", vs="safeband")}
    l5 = {(r["method"], r["kind"]): r for r in rows("results/review/L5_eswa_pv_credit.csv", rule="strict_new_opening")}
    our_type = {"outage": "outage", "step": "persistent", "ramp": "persistent"}  # ramp: our lasting-loss alarm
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
                k,
                "",
                n(l5["safeband", k]["mean"]),
                n(pv["safeband", "outage"]["fa_per_unit_year"]),
                n(l5["ours", k]["mean"]),
                n(pv["ours", our_type[k]]["fa_per_unit_year"]),
                ci(*(l5["ours minus safeband", k][c] for c in ("mean", "ci_lo", "ci_hi"))),
            ]
            for k in ("outage", "step", "ramp")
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
                else {"all": "all", "2": "2 cal. d", "3-6": "3--6 cal. d", ">=7": r"$\ge$7 cal. d"}[stops],
                r["n_faults"].split(".")[0],
            ]
        )
    # same pair by deficit days, valid stop days below the 3-day variant's matched cut (round-5 analysis M1)
    for r in rows("results/review/M1_deficit_day_bins.csv", scope="pooled", bin_kind="deficit_days_c3"):
        body.append(
            [
                "Ours, 1 d",
                "Ours, 3 d",
                body[-1][2],
                n(r["recall_1d"]),
                n(r["recall_3d"]),
                ci(r["diff_1d_minus_3d"], r["diff_lo"], r["diff_hi"]),
                {"0-1": "0--1 def. d", "2": "2 def. d", ">=3": r"$\ge$3 def. d"}[r["bin"]],
                r["n_faults"],
            ]
        )
    write(
        "ondelay",
        [
            "A (trigger)",
            "B (trigger)",
            "FA/turbine-yr",
            "Recall A",
            "Recall B",
            "A $-$ B [95\\% CI]",
            "Stops",
            "Faults",
        ],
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
