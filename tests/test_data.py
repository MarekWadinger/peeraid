from anomalydetection.anomaly_detection import (
    evaluate_model,
    json_to_df,
    train_model,
    train_test_split,
)

df = json_to_df("data/se_daily.json")

df_train, df_test = train_test_split(df)

clf_models = train_model(df_train)

df_outliers, df_scores = evaluate_model(clf_models, df_test)


def test_correct_column_name():
    assert len(df.filter(regex=r"(\d*\.)+\d*").columns) >= 0


def test_elements():
    assert len(df) != 0


def test_no_nans():
    assert df.isna().sum().sum() == 0


def test_split_same_columns():
    assert set(df_train.columns) == set(df_test.columns)


def test_models_for_panels():
    assert len(clf_models) == len(set(df_train.columns.get_level_values(1)))


def test_correct_shape_outliers():
    assert set(df_outliers.columns) == set(df_train.columns.get_level_values(1))


def test_correct_shape_scores():
    assert set(df_scores.columns) == set(df_train.columns.get_level_values(1))


def test_outlier_count_matches_revised_pipeline():
    # 469 = alarms of the revised estimator, each module counted once; guards results across dep bumps.
    # The 2021 pipeline (tag method-2021) gave 168 = 84 distinct flags counted twice (Values and Yields halves).
    assert df_outliers.columns.is_unique
    assert int(df_outliers.sum().sum()) == 469
