import pandas as pd

from anomalydetection.anomaly_detection import (
    evaluate_model,
    json_to_df,
    plot_anomaly,
    report_anomaly,
    tidy_detection,
    train_model,
    train_test_split,
)
from anomalydetection.core.model import load_model, save_model

df = json_to_df("data/se_daily.json")

pd.concat({key: df.shift(key) for key in range(0, 5)}, names=['Shift'],
          axis=1)

df_train, df_test = train_test_split(df)

clf_models = train_model(df_train)

df_outliers, df_scores = evaluate_model(clf_models, df_test)

plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)

report_anomaly(df_outliers)

save_model(clf_models, "clf_models.joblib")

clf_models = load_model("clf_models.joblib")

df_outliers, df_scores = tidy_detection("data/se_daily.json")
