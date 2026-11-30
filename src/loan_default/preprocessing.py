"""Build unfitted preprocessing pipelines and export the training input schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import DATASET_PROFILES, INTERNAL_RESERVED_COLS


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


def build_preprocessor(
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    indicator_cols: Iterable[str] = (),
    max_categories: int = 25,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for numeric imputation/indicators and bounded OHE."""
    num_list = list(numeric_cols)
    cat_list = list(categorical_cols)
    ind_set = set(indicator_cols)
    num_with_ind = [c for c in num_list if c in ind_set]
    num_plain = [c for c in num_list if c not in ind_set]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_plain:
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_plain))

    if num_with_ind:
        steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num_ind", Pipeline(steps), num_with_ind))

    if cat_list:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    max_categories=max_categories,
                    sparse_output=False,
                ),
            ),
        ])
        transformers.append(("cat", cat_pipe, cat_list))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_input_schema(
    X_train: pd.DataFrame,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    indicator_cols: Iterable[str] = (),
    max_categories: int = 25,
    borrower_id_col: str = "borrower_id",
    target_col: str = "target",
    positive_label: int = 1,
) -> dict:
    """Summarize approved input columns, types, training ranges, and missingness rules."""
    num_list = list(numeric_cols)
    cat_list = list(categorical_cols)
    ind_set = set(indicator_cols)
    n_rows = max(len(X_train), 1)

    numeric_spec: dict[str, dict] = {}
    for col in num_list:
        series = pd.to_numeric(X_train[col], errors="coerce")
        non_null = series.dropna()
        numeric_spec[col] = {
            "dtype": "float",
            "allowed_missing": True,
            "missing_indicator": col in ind_set,
            "train_missing_rate": round(float(series.isna().sum()) / n_rows, 6),
            "train_min": float(non_null.min()) if len(non_null) else None,
            "train_max": float(non_null.max()) if len(non_null) else None,
            "train_median": float(non_null.median()) if len(non_null) else None,
        }

    categorical_spec: dict[str, dict] = {}
    for col in cat_list:
        series = X_train[col].dropna().astype(str).str.strip()
        top_cats = series.value_counts().head(max_categories).index.tolist()
        categorical_spec[col] = {
            "dtype": "string",
            "allowed_missing": True,
            "max_categories": max_categories,
            "unseen_policy": "ignore",
            "train_missing_rate": round(float(X_train[col].isna().sum()) / n_rows, 6),
            "allowed_categories": top_cats,
        }

    return {
        "schema_version": "1.0",
        "dataset_profile": next(
            (name for name, profile in DATASET_PROFILES.items()
             if profile.income_col in num_list + cat_list),
            None,
        ),
        "borrower_id_column": borrower_id_col,
        "target_column": target_col,
        "positive_label": positive_label,
        "training_rows": int(len(X_train)),
        "feature_names": [*num_list, *cat_list],
        "numeric_features": numeric_spec,
        "categorical_features": categorical_spec,
        "missing_indicator_features": [c for c in num_list if c in ind_set],
    }


def save_input_schema(schema: dict, output_path: Path) -> None:
    """Persist the input schema JSON artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(schema, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path, help="Path to training borrower CSV")
    parser.add_argument("--output", type=Path, default=Path("artifacts/input_schema.json"))
    parser.add_argument("--max-categories", type=int, default=25)
    parser.add_argument("--min-indicator-rate", type=float, default=0.01)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv, low_memory=False)
    num_cols, cat_cols = infer_feature_types(train_df)
    ind_cols = select_missing_indicator_cols(
        train_df,
        num_cols,
        min_missing_rate=args.min_indicator_rate,
    )
    schema = build_input_schema(
        train_df,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        indicator_cols=ind_cols,
        max_categories=args.max_categories,
    )
    save_input_schema(schema, args.output)


if __name__ == "__main__":
    main()
