"""Score a split CSV against frozen model pipelines without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from loan_default.config import AUDIT_MODELS, DEFAULT_MODEL_DIR, DEFAULT_THRESHOLD, INTERNAL_RESERVED_COLS
from loan_default.evaluate import MODELS, write_csv
from loan_default.models import positive_scores

RESERVED_COLS = INTERNAL_RESERVED_COLS


def verify_manifest(split_df, manifest, split_name):
    ids = manifest["borrower_id"].astype("string").str.strip()
    if ids.isna().any() or (ids == "").any() or not ids.is_unique:
        raise ValueError("The manifest contains missing or overlapping borrower IDs")
    expected = manifest.loc[manifest["split"] == split_name]
    expected_pairs = set(zip(expected["borrower_id"].astype("string").str.strip(), expected["target"]))
    actual_pairs = set(zip(split_df["borrower_id"].astype("string").str.strip(), split_df["target"]))
    if actual_pairs != expected_pairs or len(expected) != len(split_df):
        raise ValueError(f"{split_name} rows and labels do not match the split manifest")


def score_saved_models(
    split_df: pd.DataFrame,
    models_dir: Path,
    output_path: Path,
    split_name: str,
    threshold: float = DEFAULT_THRESHOLD,
    feature_cols: list[str] | None = None,
    model_ids: tuple = MODELS,
) -> list[dict]:
    """Load the frozen model suite and export aligned predictions."""
    if model_ids not in (MODELS, AUDIT_MODELS):
        raise ValueError("Run metadata must specify a supported complete model suite")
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

    borrower_ids = split_df["borrower_id"].astype("string").str.strip()
    if borrower_ids.isna().any() or (borrower_ids == "").any() or not borrower_ids.is_unique:
        raise ValueError("borrower_id values must be unique and non-empty")

    labels = pd.to_numeric(split_df["target"], errors="coerce")
    if set(labels.unique()) != {0, 1}:
        raise ValueError(f"{split_name} split must contain both classes (0 and 1)")
    y_true = labels.astype(int).to_numpy()

    cols = (
        [c for c in split_df.columns if c not in RESERVED_COLS]
        if feature_cols is None
        else list(feature_cols)
    )
    if not cols or len(cols) != len(set(cols)) or RESERVED_COLS.intersection(cols):
        raise ValueError("Feature columns must be unique and exclude IDs, splits and outcomes")
    missing_cols = set(cols) - set(split_df.columns)
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {sorted(missing_cols)}")
    X = split_df[cols].copy()

    rows: list[dict] = []
    for model_id in model_ids:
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
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--metadata", type=Path, default=None, help="Optional run_metadata.json to verify features")
    parser.add_argument("--manifest", type=Path, help="Verify split membership and labels against this manifest")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    feature_cols = None
    model_ids = MODELS
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD
    if args.metadata is not None:
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        feature_cols = meta["feature_cols"]
        model_ids = tuple(meta.get("model_ids", MODELS))
        threshold = float(meta["threshold"])
        if args.threshold is not None and args.threshold != threshold:
            parser.error("--threshold must match the frozen run metadata")

    df = pd.read_csv(args.borrowers_csv, low_memory=False, dtype={"borrower_id": "string"})
    if args.manifest is not None:
        manifest = pd.read_csv(args.manifest, dtype={"borrower_id": "string"})
        verify_manifest(df, manifest, args.split)
    score_saved_models(
        split_df=df,
        models_dir=args.models_dir,
        output_path=args.output,
        split_name=args.split,
        threshold=threshold,
        feature_cols=feature_cols,
        model_ids=model_ids,
    )


if __name__ == "__main__":
    main()
