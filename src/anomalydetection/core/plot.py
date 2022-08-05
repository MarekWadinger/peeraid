"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

# Functions for plotting
# pylint: disable=import-error
import numpy as np
import pandas as pd

import plotly.io as pio
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import stats

import matplotlib
from matplotlib import pyplot as plt

from sklearn.preprocessing import MinMaxScaler


def get_plot_anomaly(
        df_outliers,
        df_scores_scaled,
        df_sma_scores):
    """

    :param df_outliers:
    :param df_scores_scaled:
    :param df_sma_scores:
    :return:
    """
    if not df_sma_scores.empty:
        fig = px.line(
            pd.melt(
                df_sma_scores.reset_index(),
                id_vars="_time",
                var_name="Module ID",
                value_name="Outlier Score",
            ).dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
            # title=f"Daily outlier score "
            #      f"({window}-day moving average) of anomalous modules",
            labels={"_time": "Date of observation"},
        )
        fig2 = px.line(
            pd.melt(
                df_scores_scaled.reset_index(),
                id_vars="_time",
                var_name="Module ID",
                value_name="Outlier Score",
            ).dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
        )
        fig3 = px.scatter(
            pd.melt(
                df_scores_scaled[df_outliers.astype(bool)].reset_index(),
                id_vars="_time",
                var_name="Module ID",
                value_name="Outlier Score",
            ).dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
            size=pd.melt(
                df_scores_scaled[df_outliers.astype(bool)].reset_index(),
                id_vars="_time",
                var_name="Module ID",
                value_name="Outlier Score",
            )
            .dropna()["Outlier Score"]
            .abs(),
            size_max=10,
        )
        fig2.update_traces(dict(line_width=0.4))
        for i, _ in enumerate(fig2.data):
            fig.add_trace(fig2.data[i])
        for i, _ in enumerate(fig3.data):
            fig.add_trace(fig3.data[i])

        fig.add_hline(0)

        fig = update_layout(fig)
        fig.update_layout(
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        )

        # plotly.offline.plot(fig)

        fig.show()


def update_layout(
        fig,
        title: str = None):
    """
    Figure layout defaults.

    :param fig:
    :param title:
    :return:
    """
    return fig.update_layout(
        title=title,
        autosize=True,
        height=700,
        width=1300,
        bargap=0,
        hovermode="closest",
        showlegend=True,
        legend_x=1.2,
        template="simple_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#E5ECF6",
        scene=dict(
            xaxis=dict(
                backgroundcolor="#E5ECF6",
                gridcolor="white",
                linecolor="white",
                gridwidth=2,
                showbackground=True,
                ticks="",
                zerolinecolor="white",
            ),
            yaxis=dict(
                backgroundcolor="#E5ECF6",
                gridcolor="white",
                linecolor="white",
                gridwidth=2,
                showbackground=True,
                ticks="",
                zerolinecolor="white",
            ),
        ),
        ternary=dict(
            aaxis=dict(gridcolor="white", linecolor="white"),
            baxis=dict(gridcolor="white", linecolor="white"),
            bgcolor="#E5ECF6",
            caxis=dict(gridcolor="white", linecolor="white"),
        ),
        xaxis=dict(
            zeroline=False,
            showgrid=True,
            gridcolor="white",
            zerolinecolor="white",
        ),
        yaxis=dict(
            zeroline=True,
            showgrid=True,
            gridcolor="white",
            zerolinecolor="black",
        ),
    )


def get_lim_delta(
        ser_floats: pd.Series | pd.DataFrame
) -> (int | float, int | float, int | float):
    """
    Specifies interval over which the np.linspace will be created

    :param pd.Series | pd.DataFrame ser_floats:
        Series of values for which min and max will be evaluated.
    :return: (int | float, int | float, int | float)
    """
    x_lim_min, x_lim_max = ser_floats.min(), ser_floats.max()
    x_delta = 0.05 * (x_lim_max - x_lim_min)
    return x_lim_min, x_lim_max, x_delta


def make_linspace(
        x_lim_min: np.ndarray | int | float,
        x_lim_max: np.ndarray | int | float,
        x_delta: np.ndarray | int | float,
        num: int = 50):
    """
    Return evenly spaced numbers over a specified interval.
    :param array_like x_lim_min:
        The starting value of the sequence.
    :param array_like x_lim_max:
        The end value of the sequence
    :param array_like x_delta:
        Value to resize range with.
    :param int, optional num:
        Number of samples to generate. Default is 50. Must be non-negative.
    :return: ndarray
    """
    return np.linspace(x_lim_min - x_delta, x_lim_max + x_delta, num)


def build_meshgrid(
        df_floats: pd.DataFrame,
        num: int = 100):
    """
    Return coordinate matrices of compatible size with DataFrame.
    :param pd.DataFrame df_floats:
    :param int, optional num:
    :return: ndarray
    """
    # coordinate array for vectorized evaluation of raw anomaly scores
    # TODO: Coarser grid sometimes returns error when plotting (threshold out of
    #  [zz_.min();zz_.max()]).
    lims = get_lim_delta(df_floats)
    return np.meshgrid(*make_linspace(*lims, num).T)


def plot_outlier_detection_plotly(
        df_floats: pd.DataFrame,
        y_pred: np.ndarray,
        clf,
        clf_name: str = None,
        scaler=None,
):
    """Return contourf plot of the anomaly detection model.

    Plots contourf plot of decision scores marking area
    where data points would be considered inliers.

    Parameters
        ----------
        df_floats:
            pd.DataFrame with elements as floats.
        y_pred:
            numpy array of the same length as df_floats that assigns 0/1
            (inlier/outlier) to each observation according to fitted model.
        clf:
            fitted model.
        clf_name:
            name of fitted model.
        scaler:
            estimator that was used to change range of df_floats DataFrame

    Returns
        -------
        Contourf plot.
    """
    fig = go.Figure()

    # TODO: Add core to multiple variables
    if df_floats.shape[1] == 2:
        two_dim = True
    else:
        two_dim = False
        print("Plotting first two variables.")

    # For Google Colab
    # plotly.offline.init_notebook_mode(connected=True)

    if two_dim:
        # predict raw anomaly score
        scores_pred = clf.decision_function(df_floats) * -1
        # threshold value to consider a datapoint inlier or outlier
        threshold = stats.scoreatpercentile(
            scores_pred,
            100 * len(y_pred[y_pred == 1]) / len(y_pred)
        )

        # Build meshgrid to plot heatmap
        grid_ = build_meshgrid(df_floats, num=10)
        xx_, yy_ = grid_[0:2]
        # decision function calculates the raw anomaly score for every point
        # NOTE: CClass implementation is faster for big number of samples
        #  (>10 000). It lacks the possibility to use starred expression.
        # zz_ = clf.decision_function(np.c_[xx_.ravel(), yy_.ravel()]) * -1
        zz_ = clf.decision_function(
            np.column_stack([*map(np.ravel, grid_)])
        ) * -1

        # undo the scaling so the plot is in the same scale as input data
        if scaler:
            df_floats.iloc[:, [0, 1]] = scaler.inverse_transform(
                df_floats.iloc[:, [0, 1]])
            xx_, yy_ = build_meshgrid(df_floats, num=10)

        scaler = MinMaxScaler(feature_range=(0, 1))
        threshold_scaled = scaler.fit_transform(
            np.array([zz_.min(), threshold, zz_.max()]).reshape(-1, 1)
        ).item(1)
        # Background fill
        fig.add_trace(
            go.Contour(
                z=zz_.ravel(),
                x=xx_.ravel(),
                y=yy_.ravel(),
                colorscale=[
                    [0, "rgb(8,48,107)"],
                    [threshold_scaled, "rgb(255,255,255)"],
                    [threshold_scaled, "rgb(255,163,0)"],
                    [1, "rgb(255,163,0)"],
                ],
                line=dict(width=0),
                ncontours=600,
                zmin=zz_.min(),
                zmax=zz_.max(),
            )
        )
    # Makes it possible to turn on/off time shifting feature
    if "Time Shift" in df_floats.columns.names:
        df_floats = df_floats[0]
    # Outliers
    fig2 = px.scatter(
        df_floats[y_pred == 1].reset_index(),
        x="Values",
        y="Yields",
        # color='level_1',
        color_discrete_sequence=["black"],
        hover_name="_time",
    )
    # Inliers
    fig3 = px.scatter(
        df_floats[y_pred == 0].reset_index(),
        x="Values",
        y="Yields",
        # color='level_1',
        color_discrete_sequence=["white"],
        hover_name="_time",
    )
    fig3.update_traces(marker=dict(line=dict(width=0.2)),
                       selector=dict(mode="markers"))
    for i, _ in enumerate(fig2.data):
        fig.add_trace(fig2.data[i])
    for i, _ in enumerate(fig3.data):
        fig.add_trace(fig3.data[i])
    # Vertical Histogram
    fig.add_trace(
        go.Histogram(
            y=df_floats.iloc[:, 1].values,
            xaxis="x2",
            showlegend=False,
            marker=dict(color="rgba(0,0,0,1)"),
        )
    )
    # Horizontal Histogram
    fig.add_trace(
        go.Histogram(
            x=df_floats.iloc[:, 0].values,
            yaxis="y2",
            showlegend=False,
            marker=dict(color="rgba(0,0,0,1)"),
        )
    )

    pio.templates["myname"] = go.layout.Template(
        layout=go.Layout(plot_bgcolor="#1f77b4"))
    pio.templates.default = "simple_white"

    fig = update_layout(fig,
                        title=f"Outliers estimate by {clf_name} on whole "
                              f"population")
    fig.update_layout(
        yaxis_range=[7, 11],
        xaxis_range=[0.5, 5],
        xaxis=dict(
            zeroline=False,
            domain=[0, 0.85],
            showgrid=True,
            title=df_floats.columns[0],
            gridcolor='white',
            zerolinecolor='white',
        ),
        yaxis=dict(
            zeroline=False,
            domain=[0, 0.85],
            showgrid=True,
            title=df_floats.columns[1],
            gridcolor='white',
            zerolinecolor='white',
        ),

        xaxis2=dict(
            zeroline=True,
            domain=[0.85, 1],
            showgrid=False,
        ),
        yaxis2=dict(
            zeroline=True,
            domain=[0.85, 1],
            showgrid=False,
        ),
    )

    fig.show()
    # plotly.offline.plot(fig)


def plot_outlier_detection(
        df_floats: pd.DataFrame,
        y_labels: np.ndarray,
        clf,
        clf_name: str = None,
        scaler=None,
):
    """Return contourf plot of the anomaly detection model.

    Plots contourf plot of decision scores marking area
    where observations would be considered inliers.

    Parameters
        ----------
        df_floats:
            pd.DataFrame with floats as the elements.
        y_labels:
            numpy array of the same length as df_floats that assigns
            0/1 (inlier/outlier) to each observation according to fitted model.
        clf:
            fitted model.
        clf_name:
            name of fitted model.
        scaler:
            estimator that was used to change range of df_floats DataFrame

    Returns
        -------
        Contourf plot.
    """
    if df_floats.shape[1] > 2:
        print("Plotting first two variables...")
    elif df_floats.shape[1] < 2:
        print("Sorry can not plot less than two variables.")
        return

    # predict raw anomaly score
    y_scores = clf.decision_function(df_floats.iloc[:, [0, 1]]) * -1
    # threshold value to consider a datapoint inlier or outlier
    threshold = stats.scoreatpercentile(
        y_scores, 100 * len(y_labels[y_labels == 1]) / len(y_labels)
    )
    # Specifies interval over which the np.linspace will be created
    xx_, yy_ = build_meshgrid(df_floats)
    x_lim_min, x_lim_max, x_delta = get_lim_delta(df_floats.iloc[:, 0])
    y_lim_min, y_lim_max, y_delta = get_lim_delta(df_floats.iloc[:, 1])
    # decision function calculates the raw anomaly score for every point
    zz_ = clf.decision_function(np.c_[xx_.ravel(), yy_.ravel()]) * -1

    # undo the scaling so the plot is in the same scale as input data
    if scaler:
        df_floats.iloc[:, [0, 1]] = scaler.inverse_transform(
            df_floats.iloc[:, [0, 1]])
        xx_, yy_ = build_meshgrid(df_floats)

    # inliers_1 - inlier feature 1,  inliers_2 - inlier feature 2
    inliers_1 = (df_floats.iloc[:, 0][y_labels == 0]).values.reshape(-1, 1)
    inliers_2 = (df_floats.iloc[:, 1][y_labels == 0]).values.reshape(-1, 1)
    # outliers_1 - outlier feature 1, outliers_2 - outlier feature 2
    outliers_1 = df_floats.iloc[:, 0][y_labels == 1].values.reshape(-1, 1)
    outliers_2 = df_floats.iloc[:, 1][y_labels == 1].values.reshape(-1, 1)

    plt.figure(figsize=(10, 10))
    # fill blue map colormap from minimum anomaly score to threshold value
    plt.contourf(xx_, yy_, zz_, levels=np.linspace(zz_.min(), threshold, 50),
                 cmap=plt.cm.Blues_r)
    plt.colorbar(
        plt.contourf(xx_, yy_, zz_,
                     levels=np.linspace(zz_.min(), threshold, 50),
                     cmap=plt.cm.Blues_r)
    )
    # fill orange contour lines where range of anomaly score is
    # from threshold to maximum anomaly score
    plt.contourf(xx_, yy_, zz_, levels=[threshold, zz_.max()], colors="orange")
    # draw red contour line where anomaly score is equal to threshold
    a = plt.contour(xx_, yy_, zz_, levels=[threshold], linewidths=2,
                    colors="red")
    # draw inliers as white dots
    b = plt.scatter(inliers_1, inliers_2, c="white", s=20, edgecolor="k")
    # draw outliers as black dots
    c = plt.scatter(outliers_1, outliers_2, c="black", s=20, edgecolor="k")

    plt.axis("tight")
    # loc=2 is used for the top left corner
    plt.legend(
        [a.collections[0], b, c],
        ["learned decision function", "inliers", "outliers"],
        prop=matplotlib.font_manager.FontProperties(size=20),
        loc=2,
    )

    plt.xlim((x_lim_min - x_delta, x_lim_max + x_delta))
    plt.ylim((y_lim_min - y_delta, y_lim_max + y_delta))
    plt.xlabel(df_floats.columns[0])
    plt.ylabel(df_floats.columns[1])
    if clf_name:
        plt.title(clf_name)
    plt.show()

    return
