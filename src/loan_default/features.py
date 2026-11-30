"""Training feature types and missing indicator selection."""

from typing import Iterable

import pandas as pd

from loan_default.config import INTERNAL_RESERVED_COLS


def infer_feature_types(
    df: pd.DataFrame,
    feature_cols: Iterable[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split approved feature columns into ordered numeric and categorical lists."""
    cols = (
        [c for c in df.columns if c not in INTERNAL_RESERVED_COLS]
        if feature_cols is None
        else list(feature_cols)
    )
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in cols:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def select_missing_indicator_cols(
    X_train: pd.DataFrame,
    numeric_cols: Iterable[str],
    min_missing_rate: float = 0.0,
) -> list[str]:
    """Select numeric columns on training rows that warrant explicit missingness indicators."""
    selected: list[str] = []
    n_rows = max(len(X_train), 1)
    for col in numeric_cols:
        rate = float(X_train[col].isna().sum()) / n_rows
        if rate > 0.0 and rate >= min_missing_rate:
            selected.append(col)
    return selected
