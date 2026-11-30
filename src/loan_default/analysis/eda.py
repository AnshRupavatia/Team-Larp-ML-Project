"""Generate training-only EDA summaries and figures for Analysis B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from loan_default.config import INTERNAL_RESERVED_COLS, LOCAL_EDA_DIR, TARGET_COLUMN
from loan_default.preprocessing import infer_feature_types


def compute_missingness_table(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compute overall and class-conditional missingness rates on training rows."""
    neg = train_df[train_df[target_col] == 0]
    pos = train_df[train_df[target_col] == 1]
    rows = []
    for col in feature_cols:
        rows.append({
            "feature": col,
            "missing_overall": float(train_df[col].isna().mean()),
            "missing_non_adverse": float(neg[col].isna().mean()) if len(neg) else 0.0,
            "missing_adverse": float(pos[col].isna().mean()) if len(pos) else 0.0,
            "missing_count": int(train_df[col].isna().sum()),
            "missing_non_adverse_count": int(neg[col].isna().sum()),
            "missing_adverse_count": int(pos[col].isna().sum()),
        })
    return pd.DataFrame(rows).sort_values("missing_overall", ascending=False).reset_index(drop=True)


def plot_class_balance(y_train: pd.Series, output_path: Path) -> dict[str, float]:
    """Plot training target class counts and prevalence."""
    counts = y_train.value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    labels = ["Non-adverse (0)", "Adverse (1)"]
    values = [int(counts[0]), int(counts[1])]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=["#2b6cb0", "#c53030"], width=0.55)
    for bar, val in zip(bars, values):
        pct = 100.0 * val / max(total, 1)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Borrowers (training split)")
    ax.set_title("Training target class balance")
    ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {
        "n_train": total,
        "n_non_adverse": values[0],
        "n_adverse": values[1],
        "adverse_rate": values[1] / max(total, 1),
    }


def plot_missingness_by_class(
    missing_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 12,
) -> None:
    """Plot top-N features by missingness rate stratified by target class."""
    top = missing_df.head(top_n).iloc[::-1]
    y_pos = np.arange(len(top))
    height = 0.36

    fig, ax = plt.subplots(figsize=(7.5, max(3.5, 0.4 * len(top) + 1.2)))
    ax.barh(y_pos - height / 2, top["missing_non_adverse"] * 100, height, label="Non-adverse (0)", color="#2b6cb0")
    ax.barh(y_pos + height / 2, top["missing_adverse"] * 100, height, label="Adverse (1)", color="#c53030")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["feature"], fontsize=8)
    ax.set_xlabel("Missingness (%)")
    ax.set_title("Training missingness by outcome class")
    ax.legend(fontsize=8)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_class_conditional_distributions(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    output_path: Path,
    target_col: str = TARGET_COLUMN,
    selected_cols: list[str] | None = None,
) -> list[str]:
    """Plot class-conditional distributions for two key numeric features."""
    if selected_cols:
        cols = [c for c in selected_cols if c in numeric_cols][:2]
    else:
        preferred = [
            c
            for c in (
                "EXT_SOURCE_2",
                "EXT_SOURCE_3",
                "AMT_INCOME_TOTAL",
                "AMT_CREDIT",
                "DAYS_BIRTH",
                "int_rate",
                "annual_inc",
                "dti",
                "fico_range_low",
                "loan_amnt",
            )
            if c in numeric_cols
        ]
        cols = preferred[:2] if len(preferred) >= 2 else numeric_cols[:2]

    if len(cols) < 2:
        raise ValueError("At least two numeric features are required for class-conditional plots")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col in zip(axes, cols):
        neg_vals = pd.to_numeric(train_df.loc[train_df[target_col] == 0, col], errors="coerce").dropna()
        pos_vals = pd.to_numeric(train_df.loc[train_df[target_col] == 1, col], errors="coerce").dropna()
        ax.hist(neg_vals, bins=20, density=True, alpha=0.55, label="Non-adverse (0)", color="#2b6cb0")
        ax.hist(pos_vals, bins=20, density=True, alpha=0.55, label="Adverse (1)", color="#c53030")
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(f"{col} by outcome")
        ax.legend(fontsize=8)
    fig.suptitle("Class-conditional feature distributions (training split)", y=1.02)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return cols


def plot_categorical_default_rates(
    train_df: pd.DataFrame,
    categorical_cols: list[str],
    output_path: Path,
    target_col: str = TARGET_COLUMN,
    selected_col: str | None = None,
) -> str | None:
    """Plot adverse-outcome rate across categories for a key categorical feature."""
    col = selected_col
    if col is None:
        for candidate in (
            "NAME_EDUCATION_TYPE",
            "NAME_INCOME_TYPE",
            "OCCUPATION_TYPE",
            "grade",
            "term",
            "home_ownership",
            "purpose",
        ):
            if candidate in categorical_cols:
                col = candidate
                break
        if col is None and categorical_cols:
            col = categorical_cols[0]
    if col is None:
        return None

    categories = train_df[col].fillna("__missing__").astype(str)
    grouped = (
        train_df[target_col].groupby(categories, observed=False)
        .agg(["count", "mean"])
        .sort_values("mean", ascending=True)
    )
    if len(grouped) > 12:
        grouped = grouped.nlargest(12, "count").sort_values("mean", ascending=True)

    fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.38 * len(grouped) + 1.0)))
    bars = ax.barh(grouped.index, grouped["mean"] * 100, color="#dd6b20")
    for bar, count in zip(bars, grouped["count"]):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"n={count:,}",
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("Adverse outcome rate (%)")
    ax.set_title(f"Training adverse rate by {col}")
    ax.set_xlim(0, max(grouped["mean"] * 100) * 1.22 if len(grouped) else 100)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return col


def run_eda(
    train_df: pd.DataFrame,
    output_dir: Path,
    target_col: str = TARGET_COLUMN,
    feature_cols: list[str] | None = None,
) -> dict:
    """Run training-only EDA and write figures + summary JSON."""
    if "split" in train_df.columns:
        unique_splits = set(train_df["split"].dropna().astype(str).unique())
        if unique_splits != {"train"}:
            raise ValueError(f"EDA must run on training rows only; found splits {sorted(unique_splits)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cols = (
        [c for c in train_df.columns if c not in INTERNAL_RESERVED_COLS]
        if feature_cols is None
        else list(feature_cols)
    )
    numeric_cols, categorical_cols = infer_feature_types(train_df, cols)

    balance_stats = plot_class_balance(train_df[target_col], output_dir / "class_balance.png")
    missing_df = compute_missingness_table(train_df, cols, target_col=target_col)
    missing_df.to_csv(output_dir / "missingness_summary.csv", index=False)
    plot_missingness_by_class(missing_df, output_dir / "missingness_by_class.png")
    plotted_numeric = plot_class_conditional_distributions(
        train_df,
        numeric_cols,
        output_dir / "feature_distributions.png",
        target_col=target_col,
    )
    plotted_cat = plot_categorical_default_rates(
        train_df,
        categorical_cols,
        output_dir / "categorical_default_rates.png",
        target_col=target_col,
    )

    summary = {
        **balance_stats,
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(categorical_cols),
        "plotted_numeric_features": plotted_numeric,
        "plotted_categorical_feature": plotted_cat,
    }
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path, help="Path to training-only borrower CSV")
    parser.add_argument("--output", type=Path, default=LOCAL_EDA_DIR)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv, low_memory=False)
    run_eda(train_df, args.output)


if __name__ == "__main__":
    main()
