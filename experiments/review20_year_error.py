"""Per-year error of the stop-length decomposition (two bins), post hoc arithmetic on the stored H9 rows.

Predicted gap of a farm-year = P_le2 * g_le2 + (1 - P_le2) * g_ge3, with the pooled development bin gaps
g_le2 = (60 * 0.40 + 109 * 0.63) / 169 and g_ge3 = -0.01 (M1, A1 cuts). Writes results/review20/H9_year_error.csv.
"""

from pathlib import Path

import pandas as pd

OUT = Path("results/review20")
G_LE2 = (60 * 0.40 + 109 * 0.63) / 169
G_GE3 = -0.01


def main() -> None:
    rows = pd.read_csv(OUT / "H9_year_spread_rows.csv")
    rows = rows[rows["n_stops"] >= 10].copy()
    rows["predicted_gap"] = rows["P_le2"] * G_LE2 + (1 - rows["P_le2"]) * G_GE3
    rows["error"] = rows["predicted_gap"] - rows["d_1d_3d"]
    cols = ["fleet", "year", "n_stops", "P_le2", "d_1d_3d", "predicted_gap", "error"]
    rows[cols].to_csv(OUT / "H9_year_error.csv", index=False)
    print(rows[cols].round(3).to_string(index=False))
    print(
        "max |error|:", round(rows["error"].abs().max(), 3), "median |error|:", round(rows["error"].abs().median(), 3)
    )


if __name__ == "__main__":
    main()
