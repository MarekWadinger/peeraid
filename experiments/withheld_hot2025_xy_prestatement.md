# Pre-statement: withheld year, duration rule with separate event sets

Question: the withheld Hill of Towie 2025 scoring counted the duration rule's minor and major rules as one flag. How
many exempt false alarms and what recall does the duration rule have there when its two rules are separate event sets
(`peer.rule_xy_tickets`), as the published method defines them?

Settings: [`withheld_hot2025_xy.toml`](withheld_hot2025_xy.toml), the fold of [`withheld_hot2025.py`](withheld_hot2025.py)
(history 2024, scored 2025), the duration rule at its published setting only. Our method is not run, tuned or re-scored; the
stored run `results/withheld_hot2025/20261025T203807Z-4b3ac9a` stays the record of the pre-registered verdicts P1-P4.

Expected reading: more exempt false alarms and slightly higher recall than the merged flag (0.31), as on the three
development farms (Hill of Towie 3.62 to 4.68 false alarms per turbine-year). Verdict rule: none; descriptive. The P2
margin needs our recall at the new count and is not computed here. Post hoc and exploratory; to be disclosed.
