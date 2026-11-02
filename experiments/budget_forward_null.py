"""Two-year stationary null for the budget-forward test (post hoc, on stored targets; reviewers' round 2).

A perfectly stationary fleet whose count is Poisson with mean T at the cut that hits the target. The cut is set on a
noisy year: the calibration count N ~ Poisson(T) is matched to T by scaling the rate by T / N (a locally
proportional count-cut curve), so the scored year's count is Poisson(T * T / N). Share of farm-years within
[0.8, 1.25] T, per row of results/budget_forward/farm_years.csv, averaged by target and variant (single year only).
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/budget_forward")
RNG = np.random.default_rng(20261102)
DRAWS = 200_000


def in_band(target: float) -> float:
    cal = RNG.poisson(target, DRAWS)
    cal = np.maximum(cal, 1)  # a zero year cannot be matched; the grid then takes its most sensitive cut
    test = RNG.poisson(target * target / cal)
    ratio = test / target
    return float(((ratio >= 0.8) & (ratio <= 1.25)).mean())


def main() -> None:
    rows = pd.read_csv(OUT / "farm_years.csv")
    rows = rows[rows["variant"] == "single"].copy()
    rows["null_two_year"] = [in_band(t) for t in rows["test_target"]]
    rows["in_band"] = rows["ratio"].between(0.8, 1.25)
    keys = ["kind", "rate"]
    out = rows.groupby(keys).agg(
        observed=("in_band", "mean"),
        poisson_one_year=("poisson_in_band", "mean"),
        null_two_year=("null_two_year", "mean"),
        n=("in_band", "size"),
    )
    by_farm = rows.groupby(keys + ["farm"]).agg(
        observed=("in_band", "mean"), null_two_year=("null_two_year", "mean"), n=("in_band", "size")
    )
    out.to_csv(OUT / "null_two_year.csv")
    by_farm.to_csv(OUT / "null_two_year_by_farm.csv")
    print(out.round(3).to_string())
    print(by_farm.round(3).to_string())


if __name__ == "__main__":
    main()
