"""Benchmark model definitions for loan default prediction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import IncrementalPCA, PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from loan_default.config import MODELS, RANDOM_SEED
from loan_default.preprocessing import build_preprocessor

MODEL_IDS = MODELS


@dataclass(frozen=True)
class ModelConfig:
    """Shared complexity, preprocessing, and resource settings for benchmarks."""

    seed: int = RANDOM_SEED
    threads: int = 1
    max_categories: int = 25
    pca_variance: float = 0.95
    incremental_pca_components: int = 32
    incremental_pca_batch_size: int = 2048
    use_incremental_pca: bool = False
    logistic_max_iter: int = 3000
    dt_max_depth: int = 6
    dt_min_samples_leaf: int = 5
    rf_estimators: int = 100
    rf_max_depth: int = 8
    rf_min_samples_leaf: int = 5
    ada_estimators: int = 100
    ada_max_depth: int = 2
    ada_learning_rate: float = 0.5
    gb_estimators: int = 100
    gb_max_depth: int = 3
    gb_learning_rate: float = 0.1
    xgb_estimators: int = 100
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.1


class AdaptivePCA(BaseEstimator, TransformerMixin):
    """PCA transformer with automatic IncrementalPCA fallback for wide/large matrices."""

    def __init__(
        self,
        variance_threshold: float = 0.95,
        max_incremental_components: int = 32,
        batch_size: int = 2048,
        force_incremental: bool = False,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.max_incremental_components = max_incremental_components
        self.batch_size = batch_size
        self.force_incremental = force_incremental
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> AdaptivePCA:
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        self.n_input_features_ = int(n_features)
        self.used_incremental_ = False

        if not self.force_incremental:
            try:
                pca = PCA(
                    n_components=self.variance_threshold,
                    svd_solver="full",
                    random_state=self.random_state,
                )
                pca.fit(X_arr)
                self.projector_ = pca
                self.n_components_ = int(pca.n_components_)
                self.explained_variance_ratio_ = pca.explained_variance_ratio_
                return self
            except MemoryError:
                pass

        n_comp = max(1, min(self.max_incremental_components, n_samples, n_features))
        effective_batch = max(n_comp, min(self.batch_size, n_samples))
        ipca = IncrementalPCA(n_components=n_comp, batch_size=effective_batch)
        ipca.fit(X_arr)
        self.projector_ = ipca
        self.used_incremental_ = True
        self.n_components_ = int(ipca.n_components_)
        self.explained_variance_ratio_ = ipca.explained_variance_ratio_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.projector_.transform(np.asarray(X, dtype=np.float64))


def _build_estimator(model_id: str, config: ModelConfig) -> BaseEstimator:
    if model_id == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            random_state=config.seed, n_jobs=config.threads, deterministic=True,
            force_col_wise=True, verbosity=-1,
        )
    if model_id == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            random_seed=config.seed, thread_count=config.threads,
            verbose=False, allow_writing_files=False,
        )
    if model_id in ("pca_logistic", "logistic_reference"):
        return LogisticRegression(
            max_iter=config.logistic_max_iter,
            random_state=config.seed,
        )
    if model_id == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=config.dt_max_depth,
            min_samples_leaf=config.dt_min_samples_leaf,
            random_state=config.seed,
        )
    if model_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=config.rf_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            n_jobs=config.threads,
            random_state=config.seed,
        )
    if model_id == "adaboost":
        base_tree = DecisionTreeClassifier(
            max_depth=config.ada_max_depth,
            random_state=config.seed,
        )
        return AdaBoostClassifier(
            estimator=base_tree,
            n_estimators=config.ada_estimators,
            learning_rate=config.ada_learning_rate,
            random_state=config.seed,
        )
    if model_id == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=config.gb_estimators,
            max_depth=config.gb_max_depth,
            learning_rate=config.gb_learning_rate,
            subsample=0.8,
            random_state=config.seed,
        )
    if model_id == "xgboost":
        return XGBClassifier(
            n_estimators=config.xgb_estimators,
            max_depth=config.xgb_max_depth,
            learning_rate=config.xgb_learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=config.threads,
            random_state=config.seed,
        )
    raise ValueError(f"Unknown model_id: {model_id}")


def build_model_pipeline(
    model_id: str,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    indicator_cols: Iterable[str] = (),
    config: ModelConfig | None = None,
) -> Pipeline:
    """Create an unfitted preprocessing-plus-model pipeline for one benchmark ID."""
    cfg = config or ModelConfig()
    scale_numeric = model_id in ("pca_logistic", "logistic_reference")
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        indicator_cols=indicator_cols,
        max_categories=cfg.max_categories,
        scale_numeric=scale_numeric,
    )
    steps: list[tuple[str, object]] = [("preprocessor", preprocessor)]
    if model_id == "pca_logistic":
        steps.append((
            "pca",
            AdaptivePCA(
                variance_threshold=cfg.pca_variance,
                max_incremental_components=cfg.incremental_pca_components,
                batch_size=cfg.incremental_pca_batch_size,
                force_incremental=cfg.use_incremental_pca,
                random_state=cfg.seed,
            ),
        ))
    steps.append(("classifier", _build_estimator(model_id, cfg)))
    return Pipeline(steps)


def build_all_pipelines(
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    indicator_cols: Iterable[str] = (),
    config: ModelConfig | None = None,
) -> dict[str, Pipeline]:
    """Create unfitted pipelines for all seven course benchmark IDs."""
    num_list = list(numeric_cols)
    cat_list = list(categorical_cols)
    ind_list = list(indicator_cols)
    return {
        model_id: build_model_pipeline(
            model_id=model_id,
            numeric_cols=num_list,
            categorical_cols=cat_list,
            indicator_cols=ind_list,
            config=config,
        )
        for model_id in MODEL_IDS
    }


def extract_pca_report(pipeline: Pipeline) -> dict:
    """Summarize retained components and explained variance for the PCA pipeline."""
    if "pca" not in pipeline.named_steps:
        raise ValueError("Pipeline does not contain a 'pca' step")
    pca = pipeline.named_steps["pca"]
    ratios = [float(v) for v in pca.explained_variance_ratio_]
    return {
        "input_features": int(pca.n_input_features_),
        "n_components": int(pca.n_components_),
        "cumulative_explained_variance": float(sum(ratios)),
        "explained_variance_ratio": ratios,
        "used_incremental_pca": bool(pca.used_incremental_),
    }


def describe_model_settings(config: ModelConfig) -> dict:
    """Return serializable benchmark settings for run_metadata.json."""
    return asdict(config)


def positive_scores(pipeline: Pipeline, X) -> np.ndarray:
    """Compute positive-class probabilities and enforce finite [0, 1] bounds."""
    classes = np.asarray(pipeline.classes_)
    positive = np.flatnonzero(classes == 1)
    if positive.size != 1 or classes.size != 2:
        raise ValueError("Probability scoring requires a binary classifier with positive label 1")
    # LightGBM creates default feature labels even when its input is an array.
    # The preceding ColumnTransformer supplies the same ordered array at fit and score.
    estimator = pipeline[-1] if isinstance(pipeline, Pipeline) else pipeline
    with warnings.catch_warnings():
        if type(estimator).__module__ == "lightgbm.sklearn":
            warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
                                    category=UserWarning)
        scores = np.asarray(pipeline.predict_proba(X)[:, positive[0]], dtype=np.float64)
    if not np.all(np.isfinite(scores)) or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("Predicted scores must be finite and within [0, 1]")
    return scores
