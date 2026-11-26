"""Reproduce the Home Credit timing sensitivity and aggregate error review."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.data import HOME_CREDIT_TIMING_UNCERTAIN
from src.evaluate import load_predictions, write_csv
from src.models import ModelConfig, build_model_pipeline, positive_scores
from src.preprocess import infer_feature_types, select_missing_indicator_cols

def timing_sensitivity(root, run, metadata):
    train = pd.read_csv(root / "splits/train_borrowers.csv", dtype={"borrower_id": str})
    validation = pd.read_csv(root / "splits/validation_borrowers.csv", dtype={"borrower_id": str})
    full = load_predictions(run / "predictions.csv", "validation")["xgboost"]
    actual = validation["target"].to_numpy()
    baseline = [full[key] for key in validation["borrower_id"]]
    if len(validation) != len(full) or any(row[0] != label for row, label in zip(baseline, actual)):
        raise ValueError("Validation predictions do not match exported rows or labels")
    original = metadata["feature_cols"]
    if not HOME_CREDIT_TIMING_UNCERTAIN.issubset(original):
        raise ValueError("Expected timing-sensitive Home Credit fields")
    features = [name for name in original if name not in HOME_CREDIT_TIMING_UNCERTAIN]
    numeric, categorical = infer_feature_types(train, features)
    indicators = select_missing_indicator_cols(train, numeric, metadata["min_indicator_rate"])
    config = ModelConfig(**metadata["model_settings"])
    pipeline = build_model_pipeline("xgboost", numeric, categorical, indicators, config)
    with threadpool_limits(limits=config.threads):
        pipeline.fit(train[features], train["target"])
        reduced_scores = positive_scores(pipeline, validation[features])
    return [
        {"feature_set": name, "features": count, "roc_auc": roc_auc_score(actual, scores),
         "average_precision": average_precision_score(actual, scores)}
        for name, count, scores in (
            ("full application snapshot", len(original), [row[1] for row in baseline]),
            ("exclude six timing-uncertain fields", len(features), reduced_scores),
        )
    ]


def error_review(root, run):
    scores = load_predictions(run / "test_predictions.csv", "test")["xgboost"]
    columns = ["borrower_id", "target", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_INCOME_TOTAL"]
    cases = pd.read_csv(root / "splits/test_borrowers.csv", usecols=columns, dtype={"borrower_id": str})
    aligned = [scores[key] for key in cases["borrower_id"]]
    if len(cases) != len(scores) or any(row[0] != label for row, label in zip(aligned, cases["target"])):
        raise ValueError("Test predictions do not match exported rows or labels")
    cases = cases.assign(score=[row[1] for row in aligned])
    cutoff = json.loads((run / "cost_rules.json").read_text(encoding="utf-8"))
    if cutoff["model_id"] != "xgboost":
        raise ValueError("The review expects frozen XGBoost policies")
    rows = []
    for threshold in (0.50, cutoff["thresholds"]["10"]):
        adverse = cases[cases["target"] == 1]
        for name, group in adverse.groupby(adverse["score"] >= threshold):
            row = {"threshold": threshold, "adverse_outcome_group": "caught" if name else "missed", "n": len(group)}
            for column in ("score", *columns[2:]):
                observed = group[column].dropna()
                row[f"{column}_observed"] = len(observed)
                row[f"{column}_median"] = observed.median() if len(observed) else None
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run root containing splits/ and run/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = args.root / "run"
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    sensitivity = timing_sensitivity(args.root, run, metadata)
    errors = error_review(args.root, run)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "timing_sensitivity.csv", sensitivity)
    write_csv(args.output / "adverse_case_comparison.csv", errors)


if __name__ == "__main__":
    main()
