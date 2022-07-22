"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

from time import time
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.anomalydetection.anomaly_detection import json_to_df
from src.anomalydetection.anomaly_detection import train_model
from src.anomalydetection.anomaly_detection import evaluate_model
from src.anomalydetection.se_api_process import get_se_as_df

data = get_se_as_df("../../tests/se_daily.json")
df = json_to_df(data)

a = pd.DataFrame()

t_mean = []
t_u = []
t_l = []
e_mean = []
e_u = []
e_l = []

clf = train_model(df, random_state_num=None)

xx = list(range(10, 91, 10))

for j in xx:
    t = []
    e = []

    for i in range(50):
        start = time()
        clf_models = train_model(df[0:j], random_state_num=None)
        t.append(time() - start)

    for i in range(50):
        start = time()
        df_outliers, df_scores = evaluate_model(clf,
                                                df[0:j],
                                                negative_aware=True,
                                                weight_yields=10)
        e.append(time() - start)

    t_mean.append(np.mean(t))
    t_u.append(np.mean(t) + np.std(t))
    t_l.append(np.mean(t) - np.std(t))
    e_mean.append(np.mean(e))
    e_u.append(np.mean(e) + np.std(e))
    e_l.append(np.mean(e) - np.std(e))

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=xx + xx[::-1],
        y=t_u + t_l[::-1],
        fill="toself",
        fillcolor="rgba(0,114,189,0.2)",
        line_color="rgba(255,255,255,0)",
        name="Training [Apple M1]",
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=xx + xx[::-1],
        y=e_u + e_l[::-1],
        fill="toself",
        fillcolor="rgba(217,83,25,0.2)",
        line_color="rgba(255,255,255,0)",
        name="Evaluation [Apple M1]",
        showlegend=False,
    )
)

fig.add_trace(
    go.Scatter(
        x=xx,
        y=t_mean,
        line_color="rgb(0,114,189)",
        name="Training [Apple M1]",
    )
)
fig.add_trace(
    go.Scatter(
        x=xx,
        y=e_mean,
        line_color="rgb(217,83,25)",
        name="Evaluation [Apple M1]",
    )
)

fig.add_trace(
    go.Scatter(
        x=xx + xx[::-1],
        y=t_u + t_l[::-1],
        fill="toself",
        fillcolor="rgba(237,177,32,0.2)",
        line_color="rgba(255,255,255,0)",
        name="Training [Ryzen 5 3600X]",
        showlegend=False,
    )
)
fig.add_trace(
    go.Scatter(
        x=xx + xx[::-1],
        y=e_u + e_l[::-1],
        fill="toself",
        fillcolor="rgba(126,47,142,0.2)",
        line_color="rgba(255,255,255,0)",
        name="Evaluation [Ryzen 5 3600X]",
        showlegend=False,
    )
)

fig.add_trace(
    go.Scatter(
        x=xx,
        y=t_mean,
        line_color="rgb(237,177,32)",
        name="Training [Ryzen 5 3600X]",
    )
)
fig.add_trace(
    go.Scatter(
        x=xx,
        y=e_mean,
        line_color="rgb(126,47,142)",
        name="Evaluation [Ryzen 5 3600X]",
    )
)

fig.update_layout(
    autosize=True,
    xaxis=dict(
        title="No. Observations",
        range=[10, 90],
    ),
    yaxis=dict(title="Time [s]"),
)
fig.update_layout(legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))

fig.update_traces(mode="lines")
fig.show()
