"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger

Serves for modules integrity testing
"""

from src.anomalydetection.anomaly_plot import plot_outlier_detection_plotly


def get_plot(df, df_outliers, clf_models, num):
    """
    Returns outlier detection plot
    :param df:
    :param df_outliers:
    :param clf_models:
    :param num:
    :return:
    """
    df_l = df.stack().xs(num, level=1)
    out_l = df_outliers.stack().xs(num, level=1)
    clf = clf_models[num]
    classifier = "K Nearest Neighbors"
    plot_outlier_detection_plotly(df_l, out_l, clf, classifier)


# for i in clf_models.keys():
#     if i == "1.6.7":
#         get_plot(df_train, df_outliers, clf_models, i)
