"""Train all seven benchmark pipelines and export validation, timing, and schema artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from loan_default.config import (
    DATASET_PROFILES, DEFAULT_SAMPLE_SIZE, DEFAULT_THRESHOLD, DEFAULT_TRAIN_RUN, INPUT_SCHEMA_FILE,
    INTERNAL_RESERVED_COLS, MIN_BORROWERS, MIN_FEATURES, MODELS_SUBDIR, RANDOM_SEED, RUN_METADATA_FILE,
)
from loan_default.data import load_and_prepare
from loan_default.evaluate import write_csv
from loan_default.models import (
    MODEL_IDS,
    ModelConfig,
    build_all_pipelines,
    describe_model_settings,
    extract_pca_report,
    positive_scores,
)
from loan_default.preprocessing import (
    build_input_schema,
    infer_feature_types,
    save_input_schema,
    select_missing_indicator_cols,
)


def _measure_warm_inference_ms(pipeline, X: pd.DataFrame, repeats: int) -> float:
    if len(X) == 0:
        raise ValueError("Validation data must be non-empty for inference timing")
    # Warm up once before timing repeated predictions on identical rows.
    positive_scores(pipeline, X)
    timings_sec = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        positive_scores(pipeline, X)
        timings_sec.append(time.perf_counter() - start)
    median_sec = max(float(median(timings_sec)), 1e-9)
    return float(median_sec * 1000.0 * (1000.0 / len(X)))


def train_and_export(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    output_dir: Path,
    config: ModelConfig | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_indicator_rate: float = 0.01,
    inference_repeats: int = 5,
    demo_model_id: str = "random_forest",
    split_metadata: dict | None = None,
    prepared_pipelines: dict | None = None,
) -> dict:
    """Fit all benchmark pipelines on training rows only and export evaluation/UI artifacts."""
    cfg = config or ModelConfig()
    if cfg.threads < 1:
        raise ValueError("threads must be >= 1")
    model_ids = tuple(prepared_pipelines) if prepared_pipelines is not None else MODEL_IDS
    if demo_model_id not in model_ids:
        raise ValueError(f"Unknown demo_model_id: {demo_model_id}")
    if not feature_cols or len(feature_cols) != len(set(feature_cols)) or INTERNAL_RESERVED_COLS.intersection(feature_cols):
        raise ValueError("Feature columns must be unique and exclude IDs, split and outcome fields")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be within [0, 1]")

    for name, frame in (("train", train_df), ("validation", val_df)):
        if frame.empty:
            raise ValueError(f"{name} split is empty")
        ids = frame["borrower_id"].astype("string").str.strip()
        if ids.isna().any() or (ids == "").any() or not ids.is_unique:
            raise ValueError(f"{name} split must have unique non-missing borrower_id values")
        if set(pd.to_numeric(frame["target"], errors="coerce").unique()) != {0, 1}:
            raise ValueError(f"{name} split must contain both classes (0 and 1)")

    if set(train_df["borrower_id"].astype(str).str.strip()) & set(val_df["borrower_id"].astype(str).str.strip()):
        raise ValueError("train and validation borrower IDs must be disjoint")
    for name, frame in (("train", train_df), ("validation", val_df)):
        if "split" in frame and set(frame["split"]) != {name}:
            raise ValueError(f"Expected only {name} rows")

    X_train = train_df[feature_cols].copy()
    y_train = train_df["target"].astype(int).to_numpy()
    X_val = val_df[feature_cols].copy()
    y_val = val_df["target"].astype(int).to_numpy()
    val_ids = val_df["borrower_id"].astype(str).str.strip().tolist()

    num_cols, cat_cols = infer_feature_types(X_train, feature_cols)
    if prepared_pipelines is None:
        ind_cols = select_missing_indicator_cols(X_train, num_cols, min_missing_rate=min_indicator_rate)
    else:
        # Audited imputers discover missingness at fit. Describe only indicators the full fit creates.
        ind_cols = [name for name in num_cols if X_train[name].isna().any()]

    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / MODELS_SUBDIR
    models_dir.mkdir(parents=True, exist_ok=True)

    schema = build_input_schema(
        X_train,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        indicator_cols=ind_cols,
        max_categories=cfg.max_categories,
    )
    save_input_schema(schema, output_dir / INPUT_SCHEMA_FILE)

    pipelines = prepared_pipelines if prepared_pipelines is not None else build_all_pipelines(
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        indicator_cols=ind_cols,
        config=cfg,
    )

    machine_label = platform.node().strip() or platform.platform()
    prediction_rows: list[dict] = []
    efficiency_rows: list[dict] = []
    pca_report: dict | None = None
    demo_reload_diff: float | None = None

    for model_id in model_ids:
        pipeline = pipelines[model_id]
        if prepared_pipelines is not None:
            print(f"Fitting full training split: {model_id}", flush=True)
        fit_start = time.perf_counter()
        with threadpool_limits(limits=cfg.threads):
            pipeline.fit(X_train, y_train)
        fit_seconds = max(float(time.perf_counter() - fit_start), 1e-9)

        model_path = models_dir / f"{model_id}.joblib"
        joblib.dump(pipeline, model_path)
        model_size_mib = float(model_path.stat().st_size) / (1024.0 * 1024.0)

        with threadpool_limits(limits=cfg.threads):
            scores = positive_scores(pipeline, X_val)
            inference_ms = _measure_warm_inference_ms(pipeline, X_val, repeats=inference_repeats)

        if model_id == "pca_logistic":
            pca_report = extract_pca_report(pipeline)

        if model_id == demo_model_id:
            reloaded = joblib.load(model_path)
            with threadpool_limits(limits=cfg.threads):
                reloaded_scores = positive_scores(reloaded, X_val)
            demo_reload_diff = float(np.max(np.abs(scores - reloaded_scores)))
            if not np.allclose(scores, reloaded_scores, atol=1e-12):
                raise AssertionError(
                    f"Reloaded {model_id} predictions diverge from in-memory scores ({demo_reload_diff})"
                )

        for borrower_id, actual, score in zip(val_ids, y_val, scores):
            score_val = float(score)
            prediction_rows.append({
                "model_id": model_id,
                "split": "validation",
                "borrower_id": borrower_id,
                "y_true": int(actual),
                "score": score_val,
                "threshold": float(threshold),
                "y_pred": int(score_val >= threshold),
            })

        efficiency_rows.append({
            "model_id": model_id,
            "fit_seconds": fit_seconds,
            "inference_ms_per_1000": inference_ms,
            "model_size_mib": model_size_mib,
            "machine": machine_label,
            "threads": int(cfg.threads),
        })

    write_csv(output_dir / "predictions.csv", prediction_rows)
    write_csv(output_dir / "efficiency.csv", efficiency_rows)

    if pca_report is not None:
        cumulative = 0.0
        pca_rows = []
        for idx, ratio in enumerate(pca_report["explained_variance_ratio"], start=1):
            cumulative += float(ratio)
            pca_rows.append({
                "component": idx,
                "explained_variance_ratio": float(ratio),
                "cumulative_explained_variance": cumulative,
            })
        write_csv(output_dir / "pca_variance.csv", pca_rows)

    metadata = {
        "seed": cfg.seed,
        "model_ids": list(model_ids),
        "threads": cfg.threads,
        "machine": machine_label,
        "threshold": float(threshold),
        "inference_repeats": int(inference_repeats),
        "demo_model_id": demo_model_id,
        "demo_reload_max_abs_diff": demo_reload_diff,
        "feature_count": len(feature_cols),
        "min_indicator_rate": float(min_indicator_rate) if prepared_pipelines is None else None,
        "feature_cols": feature_cols,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "indicator_cols": ind_cols,
        "split_identity": {
            "train_rows": int(len(train_df)),
            "train_prevalence": float(y_train.mean()),
            "validation_rows": int(len(val_df)),
            "validation_prevalence": float(y_val.mean()),
            **(split_metadata or {}),
        },
        "model_settings": describe_model_settings(cfg),
        "pca_report": pca_report,
    }
    (output_dir / RUN_METADATA_FILE).write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def _load_split_frames(splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
    train_path = splits_dir / "train_borrowers.csv"
    val_path = splits_dir / "validation_borrowers.csv"
    train_df = pd.read_csv(train_path, low_memory=False, dtype={"borrower_id": "string"})
    val_df = pd.read_csv(val_path, low_memory=False, dtype={"borrower_id": "string"})
    reserved = {"borrower_id", "split", "target"}
    feature_cols = [c for c in train_df.columns if c not in reserved]
    if [c for c in val_df.columns if c not in reserved] != feature_cols:
        raise ValueError("train_borrowers.csv and validation_borrowers.csv feature columns differ")
    split_meta = {"source": "splits_dir", "splits_dir": str(splits_dir)}
    return train_df, val_df, feature_cols, split_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-csv", type=Path, help="Raw lender CSV path (uses loan_default.data.load_and_prepare)")
    source.add_argument(
        "--splits-dir",
        type=Path,
        help="Directory with train_borrowers.csv and validation_borrowers.csv (test remains unread)",
    )
    parser.add_argument("--profile", default="lendingclub", choices=sorted(DATASET_PROFILES))
    parser.add_argument("--min-borrowers", type=int, default=MIN_BORROWERS)
    parser.add_argument("--min-features", type=int, default=MIN_FEATURES, help="Minimum approved predictors for --raw-csv")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TRAIN_RUN)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-categories", type=int, default=25)
    parser.add_argument("--min-indicator-rate", type=float, default=0.01)
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--incremental-pca", action="store_true")
    parser.add_argument("--inference-repeats", type=int, default=5)
    parser.add_argument("--demo-model", default="random_forest", choices=MODEL_IDS)
    args = parser.parse_args()

    config = ModelConfig(
        seed=args.seed,
        threads=args.threads,
        max_categories=args.max_categories,
        pca_variance=args.pca_variance,
        use_incremental_pca=args.incremental_pca,
    )

    if args.splits_dir is not None:
        train_df, val_df, feature_cols, split_meta = _load_split_frames(args.splits_dir)
    else:
        prepared = load_and_prepare(
            args.raw_csv,
            profile_name=args.profile,
            max_rows=args.max_rows,
            seed=args.seed,
            min_borrowers=args.min_borrowers,
            min_features=args.min_features,
        )
        # Keep test rows untouched during training and validation scoring.
        train_df = prepared.splits["train"]
        val_df = prepared.splits["validation"]
        feature_cols = prepared.feature_cols
        split_meta = {
            "source": "raw_csv",
            "profile": args.profile,
            "eligible_distinct_borrowers": prepared.audit.eligible_distinct_borrowers,
            "retained_borrowers": prepared.audit.retained_borrowers,
            "sampled": prepared.audit.sampled,
        }

    train_and_export(
        train_df=train_df,
        val_df=val_df,
        feature_cols=feature_cols,
        output_dir=args.output_dir,
        config=config,
        min_indicator_rate=args.min_indicator_rate,
        inference_repeats=args.inference_repeats,
        demo_model_id=args.demo_model,
        split_metadata=split_meta,
    )


if __name__ == "__main__":
    main()
