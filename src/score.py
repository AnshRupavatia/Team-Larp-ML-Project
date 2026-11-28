"""Score a split CSV against frozen model pipelines without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.evaluate import MODELS, write_csv
from src.models import positive_scores

RESERVED_COLS = {"borrower_id", "split", "target"}


def score_saved_models(
    split_df: pd.DataFrame,
    models_dir: Path,
    output_path: Path,
    split_name: str,
    threshold: float = 0.5,
    feature_cols: list[str] | None = None,
) -> list[dict]:
    """Load all seven frozen .joblib pipelines and export aligned predictions."""
    if split_df.empty:
        raise ValueError(f"{split_name} split is empty")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if "borrower_id" not in split_df.columns or "target" not in split_df.columns:
        raise ValueError("Input CSV must include borrower_id and target columns")
    if "split" in split_df.columns:
        observed_splits = set(split_df["split"].astype(str).str.strip())
        if observed_splits != {split_name}:
            raise ValueError(f"Expected split '{split_name}', found {sorted(observed_splits)}")

    borrower_ids = split_df["borrower_id"].astype(str).str.strip()
    if borrower_ids.isna().any() or (borrower_ids == "").any() or not borrower_ids.is_unique:
        raise ValueError("borrower_id values must be unique and non-empty")

    y_true = split_df["target"].astype(int).to_numpy()
    if set(y_true) != {0, 1}:
        raise ValueError(f"{split_name} split must contain both classes (0 and 1)")

    cols = (
        [c for c in split_df.columns if c not in RESERVED_COLS]
        if feature_cols is None
        else list(feature_cols)
    )
    missing_cols = set(cols) - set(split_df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {sorted(missing_cols)}")
    X = split_df[cols].copy()

    rows: list[dict] = []
    for model_id in MODELS:
        model_path = models_dir / f"{model_id}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing frozen model artifact: {model_path}")
        pipeline = joblib.load(model_path)
        scores = positive_scores(pipeline, X)
        for borrower_id, actual, score in zip(borrower_ids.tolist(), y_true, scores):
            score_val = float(score)
            rows.append({
                "model_id": model_id,
                "split": split_name,
                "borrower_id": borrower_id,
                "y_true": int(actual),
                "score": score_val,
                "threshold": float(threshold),
                "y_pred": int(score_val >= threshold),
            })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_path, rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("borrowers_csv", type=Path, help="Split borrower CSV (e.g. test_borrowers.csv)")
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--metadata", type=Path, default=None, help="Optional run_metadata.json to verify features")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    feature_cols = None
    if args.metadata is not None:
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        feature_cols = meta["feature_cols"]

    df = pd.read_csv(args.borrowers_csv, low_memory=False)
    score_saved_models(
        split_df=df,
        models_dir=args.models_dir,
        output_path=args.output,
        split_name=args.split,
        threshold=args.threshold,
        feature_cols=feature_cols,
    )


if __name__ == "__main__":
    main()
