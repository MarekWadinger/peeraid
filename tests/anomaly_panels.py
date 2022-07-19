from src.seanomalydetection.anomaly_detection import json_to_df
from src.seanomalydetection.anomaly_detection import train_test_split
from src.seanomalydetection.anomaly_detection import train_model
from src.seanomalydetection.anomaly_detection import evaluate_model
from src.seanomalydetection.anomaly_detection import plot_anomaly
from src.seanomalydetection.anomaly_detection import report_anomaly
from src.seanomalydetection.anomaly_detection import save_model
from src.seanomalydetection.anomaly_detection import load_model
from src.seanomalydetection.anomaly_detection import tidy_detection

df = json_to_df("../src/seanomalydetection/se_daily.json")

df_train, df_test = train_test_split(df)

clf_models = train_model(df_train)

df_outliers, df_scores = evaluate_model(clf_models, df_test)

plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)

report_anomaly(df_outliers)

save_model(clf_models, "clf_models.joblib")

clf_models = load_model("clf_models.joblib")

df_outliers, df_scores = tidy_detection("../src/seanomalydetection/se_daily.json")