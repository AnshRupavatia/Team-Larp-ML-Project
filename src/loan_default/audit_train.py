"""Run a bounded, stratified CV search and fit the full audited model suite."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from loan_default.config import AUDIT_MODELS, AUDIT_RUN, AUDIT_SPLITS, RAW_DATA_FILE
from loan_default.data import export_prepared_data, load_and_prepare
from loan_default.models import ModelConfig, build_model_pipeline, positive_scores
from loan_default.features import infer_feature_types
from loan_default.train import train_and_export
from loan_default.utils import write_csv

# Two CPU-friendly candidates per required tree/booster. The paired logistic
# pipelines use fixed settings so PCA remains the only design difference.
GRIDS = {
    "decision_tree": ({"max_depth": 4, "min_samples_leaf": 20}, {"max_depth": 6, "min_samples_leaf": 40}),
    "random_forest": ({"n_estimators": 40, "max_depth": 6}, {"n_estimators": 60, "max_depth": 8}),
    "adaboost": ({"n_estimators": 30, "learning_rate": 0.5}, {"n_estimators": 50, "learning_rate": 0.3}),
    "gradient_boosting": ({"n_estimators": 40, "max_depth": 2}, {"n_estimators": 60, "max_depth": 3}),
    "xgboost": ({"n_estimators": 40, "max_depth": 3}, {"n_estimators": 70, "max_depth": 4}),
    "lightgbm": ({"n_estimators": 40, "num_leaves": 15}, {"n_estimators": 70, "num_leaves": 31}),
    "catboost": ({"iterations": 40, "depth": 4, "learning_rate": 0.1},
                 {"iterations": 70, "depth": 6, "learning_rate": 0.1}),
}


def tune(train, features, config, tuning_rows, folds):
    frame = train
    if tuning_rows < len(train):
        frame, _ = train_test_split(train, train_size=tuning_rows, stratify=train["target"],
                                    random_state=config.seed)
    X, y = frame[features], frame["target"].to_numpy()
    numeric, categorical = infer_feature_types(train, features)
    cv = list(StratifiedKFold(folds, shuffle=True, random_state=config.seed).split(X, y))
    models, search = {}, []
    for model_id in AUDIT_MODELS:
        print(f"Cross-validating {model_id} on {len(frame):,} training rows", flush=True)
        rows = []
        for params in GRIDS.get(model_id, ({},)):
            auc, ap = [], []
            for fit, check in cv:
                pipe = build_model_pipeline(model_id, numeric, categorical, numeric, config)
                pipe.set_params(**{f"classifier__{key}": value for key, value in params.items()})
                with threadpool_limits(config.threads):
                    pipe.fit(X.iloc[fit], y[fit])
                    scores = positive_scores(pipe, X.iloc[check])
                auc.append(roc_auc_score(y[check], scores))
                ap.append(average_precision_score(y[check], scores))
            rows.append({
                "model_id": model_id, "tuning_rows": len(frame), "folds": folds,
                "params": json.dumps(params, sort_keys=True), "roc_auc_mean": np.mean(auc),
                "roc_auc_std": np.std(auc), "ap_mean": np.mean(ap), "ap_std": np.std(ap),
                "fold_roc_auc": json.dumps(auc), "fold_ap": json.dumps(ap),
            })
        best = max(rows, key=lambda row: row["roc_auc_mean"])
        search.extend({**row, "selected": row is best} for row in rows)
        models[model_id] = build_model_pipeline(model_id, numeric, categorical, numeric, config)
        models[model_id].set_params(**{
            f"classifier__{key}": value for key, value in json.loads(best["params"]).items()
        })
    return models, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DATA_FILE)
    parser.add_argument("--splits", type=Path, default=AUDIT_SPLITS)
    parser.add_argument("--run", type=Path, default=AUDIT_RUN)
    parser.add_argument("--tuning-rows", type=int, default=6000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    config = ModelConfig(threads=args.threads)
    data = load_and_prepare(args.raw, profile_name="home_credit", seed=config.seed,
                            min_borrowers=100_000, min_features=50)
    export_prepared_data(data, args.splits, features_out=args.splits / "feature_decisions.csv")
    print(json.dumps(data.audit.__dict__, indent=2), flush=True)
    pipelines, search = tune(data.splits["train"], data.feature_cols, config, args.tuning_rows, folds=3)
    args.run.mkdir(parents=True, exist_ok=True)
    write_csv(args.run / "cv_search.csv", search)
    train_and_export(
        data.splits["train"], data.splits["validation"], data.feature_cols, args.run, config,
        prepared_pipelines=pipelines, split_metadata={"profile": "home_credit"},
    )


if __name__ == "__main__":
    main()
