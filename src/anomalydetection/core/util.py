"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

from pydantic import PositiveInt

from anomalydetection._validation import validated


@validated
def get_idx_regex(level: PositiveInt):
    """Return nesting level of entity as regular expression defined as numbers
    separated by punctuation mark.

    Examples
        ----------
        level = 2 (1.6)
            r"[/s]/d*[/./-/,/;/_]/d*$"
        level = 3 (1.6.17)
            r"[/s]/d*[/./-/,/;/_]/d*[/./-/,/;/_]/d*$"

    Parameters
        ----------
        level:
            int specifying nesting level of set
            (number of ints separated by punctuation mark)

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_subsets.
    """
    return r"(?:^| )\d+(?:[\.\-\,\;\_]\d+){" + str(level - 1) + r"}"
