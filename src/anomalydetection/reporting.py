"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

import pandas as pd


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
        report_obj = Report()
        report_obj.anomaly_rate = round(
            (df_outliers.values == 1).sum() / df_outliers.size * 100, 2)

        report_obj.bad_module = df_outliers.astype(bool).sum().idxmax()
        sum_bad_module_anomaly = df_outliers[report_obj.bad_module].sum()
        sum_bad_module = df_outliers[report_obj.bad_module].count()
        report_obj.bad_module_rate = round(
            sum_bad_module_anomaly / sum_bad_module * 100, 2)

        report_obj.bad_day = df_outliers.astype(bool).sum(axis=1).idxmax()
        sum_bad_day_anomaly = df_outliers.loc[report_obj.bad_day].sum()
        sum_bad_day = df_outliers.loc[report_obj.bad_day].count()
        report_obj.bad_day_rate = round(sum_bad_day_anomaly / sum_bad_day * 100,
                                        2)

        print(
            f"""\nREPORT\
            \n--------------------
            \nAnomaly rate of all modules in dataset is\
            {report_obj.anomaly_rate:.2f}%.\
            \n\n{report_obj.bad_module} requires your attention!\
            \n{report_obj.bad_module_rate:.2f}% of observations of module\
            were considered outliers.\
            \n\n{report_obj.bad_day.strftime("%Y-%m-%d")}\
            is the most suspicious day.\
            \n{report_obj.bad_day_rate:.2f}% of observations of that day \
            were considered outliers.\
            \n\nCheck out the returned dataframe with anomalous observations.\
            \n--------------------\
            """
        )

    else:
        report_obj = Report()
        print(
            """\nREPORT\
                    \n--------------------\
                    \nCongrats, your modules work just fine. :)"""
        )

    return report_obj
