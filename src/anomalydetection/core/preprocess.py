"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

import numpy as np
import pandas as pd
from pydantic import PositiveInt
from sklearn.model_selection import train_test_split as tt_split

from anomalydetection._validation import Fraction, OpenFraction, validated
from anomalydetection.core.util import get_idx_regex


@validated
def list_na_columns(df: pd.DataFrame, max_na_fraction: Fraction = 0.1) -> np.ndarray:
    """List invalid columns due to number of NAs over given threshold.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        np.ndarray listing names of invalid columns.
    """
    if max_na_fraction >= 1:
        max_na_fraction = max_na_fraction / 100

    sum_na_cols = df.isna().sum()

    return sum_na_cols[sum_na_cols / df.shape[0] > max_na_fraction].index.values


@validated
def dropna_columns(df: pd.DataFrame, max_na_fraction: Fraction = 0.1) -> pd.DataFrame:
    """Drop invalid columns due to number of NAs over given threshold.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        pd.DataFrame without invalid columns.
    """
    cols_to_drop = list_na_columns(df, max_na_fraction)

    return df.drop(columns=cols_to_drop)


@validated
def drop_missing(df: pd.DataFrame, max_na_fraction: Fraction = 0.1) -> pd.DataFrame:
    """Drop invalid columns given max number of NAs allowed and rows with NAs.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        pd.DataFrame with dropped invalid columns and NA entries.
    """
    df = dropna_columns(df, max_na_fraction=max_na_fraction)
    df = df[df != 0]

    return df.dropna()


@validated
def filter_cols_by_level(df: pd.DataFrame, level: PositiveInt) -> pd.DataFrame:
    """Return df with set of columns with nesting defined by level.

    Parameters
        ----------
        df:
            pd.DataFrame with columns containing name.
        level:
            int specifying nesting level of set.

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_subsets.
    """
    return df.loc[:, df.columns.str.contains(get_idx_regex(level) + "$")]


@validated
def filter_cols_by_name(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return df with columns containing name.

    Parameters
        ----------
        df:
            pd.DataFrame with columns containing name.
        name:
            string, name specific for columns to filter.

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_subsets.
    """
    # old behavior
    # return df[[i for i in df if name in i]]
    return df.loc[:, df.columns.str.contains(name)]


@validated
def drop_faulty_telemetry(df: pd.DataFrame):
    """Drop outages which might result in great negative impact on performance.
    Outage is specified as deviation between measured value on Inverter and
    sum of values on Strings belonging to it.

    Parameters
        ----------
        df:
            pd.DataFrame

    Returns
        -------
        pd.DataFrame with dropped outages.
    """
    df_strings = filter_cols_by_level(df, 2)
    df_inverters = filter_cols_by_level(df, 1)

    # numpy stubs have no overload for pandas operands; pandas handles the ufunc at runtime
    df_diffs: pd.Series = np.divide(df_strings.sum(axis=1), df_inverters.squeeze())  # ty: ignore[no-matching-overload]
    df = df[
        df_diffs.between(
            (df_diffs.dropna().mean() - 3 * df_diffs.dropna().std()),
            (df_diffs.dropna().mean() + 3 * df_diffs.dropna().std()),
        )
    ]

    return df


@validated
def train_test_split(
    df: pd.DataFrame,
    train_size: OpenFraction = 0.8,
    random_state_num: int = 42,
    shuffle: bool = True,
):
    """Performs train, test split on dataset.

    Parameters
        ----------
        df:
            pd.DataFrame with floats as the elements.
        train_size:
            float, fraction of dataset to be used for training
            anomaly detection model.
        random_state_num:
            int, random seed used to initialize generator.
        shuffle:
            shuffle the data before splitting.

    Returns
        -------
        pd.DataFrames.
    """
    if train_size >= 1:
        train_size = train_size / 100
    # an int seed gives the same split as the old np.random.seed side effect, and also seeds 0
    df_train, df_test = tt_split(df, train_size=train_size, random_state=random_state_num, shuffle=shuffle)

    return df_train, df_test


@validated
def robust_standardise(df_train: pd.DataFrame, df_test: pd.DataFrame | None = None):
    """Standardise every column by its own training median and 1.4826 * MAD.

    For a fleet (columns = (feature, unit)) this removes per-unit gain and offset (x = g * s + o maps to the
    standardised s), so a pooled detector compares shapes, not levels. Median and MAD tolerate < 50 % faulty
    samples. A constant column keeps scale 1.

    Parameters
        ----------
        df_train:
            pd.DataFrame the statistics are computed on.
        df_test:
            optional pd.DataFrame with the same columns, transformed with the training statistics.

    Returns
        -------
        standardised df_train, or (df_train, df_test) when df_test is given.
    """
    centre = df_train.median()
    scale = 1.4826 * (df_train - centre).abs().median()
    scale = scale.mask(scale == 0, 1.0)
    if df_test is None:
        return (df_train - centre) / scale
    return (df_train - centre) / scale, (df_test - centre) / scale
