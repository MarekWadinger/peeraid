"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as tt_split

from src.anomalydetection.core.util import get_idx_regex


def list_na_columns(
        df: pd.DataFrame,
        max_na_fraction: float = 0.1
) -> np.ndarray:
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


def dropna_columns(df: pd.DataFrame,
                   max_na_fraction: float = 0.1) -> pd.DataFrame:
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


def drop_missing(df: pd.DataFrame,
                 max_na_fraction: float = 0.1) -> pd.DataFrame:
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


def filter_cols_by_level(df: pd.DataFrame, level: int) -> pd.DataFrame:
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

    df_diffs: pd.Series = np.divide(df_strings.sum(axis=1),
                                    df_inverters.squeeze())
    df = df[
        df_diffs.between(
            (df_diffs.dropna().mean() - 3 * df_diffs.dropna().std()),
            (df_diffs.dropna().mean() + 3 * df_diffs.dropna().std()),
        )
    ]

    return df


def train_test_split(
        df: pd.DataFrame,
        train_size: float = 0.8,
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
    if random_state_num:
        random_state = np.random.seed(random_state_num)
    else:
        random_state = None

    df_train, df_test = tt_split(
        df, train_size=train_size, random_state=random_state, shuffle=shuffle
    )

    return df_train, df_test
