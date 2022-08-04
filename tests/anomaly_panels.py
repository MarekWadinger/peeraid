from src.anomalydetection.anomaly_detection import json_to_df
from src.anomalydetection.anomaly_detection import train_test_split
from src.anomalydetection.anomaly_detection import train_model
from src.anomalydetection.anomaly_detection import evaluate_model
from src.anomalydetection.anomaly_detection import plot_anomaly
from src.anomalydetection.anomaly_detection import report_anomaly
from src.anomalydetection.anomaly_detection import save_model
from src.anomalydetection.anomaly_detection import load_model
from src.anomalydetection.anomaly_detection import tidy_detection
import pandas as pd

df = json_to_df("../src/anomalydetection/se_daily.json")

pd.concat({key: df.shift(key) for key in range(0, 5)}, names=['Shift'],
          axis=1)

df_train, df_test = train_test_split(df)

clf_models = train_model(df_train)

df_outliers, df_scores = evaluate_model(clf_models, df_test)

plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)

report_anomaly(df_outliers)

save_model(clf_models, "clf_models.joblib")

clf_models = load_model("clf_models.joblib")

df_outliers, df_scores = tidy_detection("../src/anomalydetection/se_daily.json")
