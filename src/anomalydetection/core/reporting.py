"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

import pandas as pd

from anomalydetection._validation import validated


class Report:
    """
    Report object.
    """

    def __init__(
        self,
        anomaly_rate=None,
        bad_module=None,
        bad_module_rate=None,
        bad_day=None,
        bad_day_rate=None,
    ):
        self.anomaly_rate = anomaly_rate
        self.bad_module = bad_module
        self.bad_module_rate = bad_module_rate
        self.bad_day = bad_day
        self.bad_day_rate = bad_day_rate


@validated
def report_anomaly(df_outliers: pd.DataFrame) -> Report:
    """Return report object and prints out reporting.

    Parameters
        ----------
        df_outliers:
            pd.DataFrame in wide format containing outlier labels.

    Returns
        -------
        Report object with reporting entities.
    """
    if df_outliers.astype(bool).sum().sum() > 0:
        report = Report()
        report.anomaly_rate = round((df_outliers.values == 1).sum() / df_outliers.size * 100, 2)

        report.bad_module = df_outliers.astype(bool).sum().idxmax()
        sum_bad_module_anomaly = df_outliers[report.bad_module].sum().iloc[0]
        sum_bad_module = df_outliers[report.bad_module].count().iloc[0]
        report.bad_module_rate = round(sum_bad_module_anomaly / sum_bad_module * 100, 2)

        report.bad_day = df_outliers.astype(bool).sum(axis=1).idxmax()
        sum_bad_day_anomaly = df_outliers.loc[report.bad_day].sum()
        sum_bad_day = df_outliers.loc[report.bad_day].count()
        report.bad_day_rate = round(sum_bad_day_anomaly / sum_bad_day * 100, 2)

        print(
            f"REPORT\n"
            f"{'=' * 43}\n"
            f"{'Health of grid':25s}{'':7s}\t"
            f"{100 - report.anomaly_rate:>6.2f}%\n"
            f"{'Health most anomalous':25s}{report.bad_module:7s}\t"
            f"{100 - report.bad_module_rate:>6.2f}%\n"
            f"{'Worst day health':25s}"
            # idxmax over a DatetimeIndex is a Timestamp; pandas stubs only promise Hashable
            f"{report.bad_day.strftime('%Y-%m-%d'):7s}\t"  # ty: ignore[unresolved-attribute]
            f"{100 - report.bad_day_rate:>6.2f}%\n\n"
            f"Check returned dataframes with anomalies.\n"
            f"{'=' * 43}\n"
        )

    else:
        report = Report()
        print(
            """\nREPORT\
                    \n--------------------\
                    \nCongrats, your modules work just fine. :)"""
        )

    return report
