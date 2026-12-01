"""Read validated application inputs and locally saved benchmark artifacts."""

import csv
from io import StringIO
import json
from math import comb
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from loan_default.config import AUDIT_MODELS, INPUT_SCHEMA_FILE, MODELS_SUBDIR, RUN_METADATA_FILE

EVIDENCE = Path(__file__).resolve().parents[1] / "results" / "audited"
DISPLAY_NAMES = {model: model.replace("_", " ").title() for model in AUDIT_MODELS}
DISPLAY_NAMES.update(xgboost="XGBoost", lightgbm="LightGBM", catboost="CatBoost", adaboost="AdaBoost",
                     pca_logistic="PCA + logistic regression", logistic_reference="Logistic regression")


def prepare_inputs(raw, schema):
    from loan_default.data import DATASET_PROFILES, clean_sentinels

    features = schema["feature_names"]
    if raw.empty:
        raise ValueError("Add at least one row to the CSV.")
    missing = [name for name in features if name not in raw]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    profile_name = schema.get("dataset_profile")
    if profile_name is None:
        # Older saved schemas identify the dataset through its required income field.
        profile_name = next(
            (name for name, profile in DATASET_PROFILES.items() if profile.income_col in features),
            None,
        )
    profile = DATASET_PROFILES.get(profile_name)
    inputs = clean_sentinels(
        raw[features],
        extra_sentinel_strings=profile.extra_sentinel_strings if profile else (),
    )
    for name in schema["numeric_features"]:
        values = inputs[name].astype("string").str.strip()
        values = values.mask(values.fillna("").eq(""))
        if profile and name in profile.percent_cols:
            values = values.str.rstrip("%").str.strip()
        numeric = pd.to_numeric(values, errors="coerce")
        bad = values.notna() & (numeric.isna() | ~np.isfinite(numeric))
        if bad.any():
            raise ValueError(f"{name} must contain numbers or empty values.")
        inputs[name] = numeric.astype(float)
        if profile and name in profile.numeric_sentinels:
            inputs[name] = inputs[name].replace(list(profile.numeric_sentinels[name]), np.nan)
    for name in schema["categorical_features"]:
        values = inputs[name].astype("string").str.strip()
        inputs[name] = values.mask(values.fillna("").eq("")).to_numpy(dtype=object, na_value=np.nan)
    return inputs


def demo_row(schema):
    values = {name: spec["train_median"] for name, spec in schema["numeric_features"].items()}
    for name, spec in schema["categorical_features"].items():
        choices = spec["allowed_categories"]
        values[name] = choices[0] if choices else None
    return pd.DataFrame([values], columns=schema["feature_names"])


def read_uploaded_csv(payload):
    try:
        content = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the file as UTF-8 CSV and upload it again.") from exc
    try:
        reader = csv.reader(StringIO(content), strict=True)
        header = next(reader, [])
        data = [row for row in reader if row]
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV: {exc}") from exc
    if not header:
        raise ValueError("The CSV is empty. Download the example to see the required columns.")
    if len(header) != len(set(header)):
        raise ValueError("The CSV contains duplicate column names.")
    if any(len(row) != len(header) for row in data):
        raise ValueError("Every CSV row must have the same number of columns as the header.")
    return pd.DataFrame(data, columns=header, dtype="string")


def score_input(raw, schema, pipeline, threshold):
    from loan_default.models import positive_scores

    scores = positive_scores(pipeline, prepare_inputs(raw, schema))
    return pd.DataFrame({
        "row": np.arange(1, len(scores) + 1),
        "score": scores,
        "flag_at_threshold": scores >= threshold,
    })


@st.cache_resource
def load_pipeline(path, modified_ns):
    # Load only locally generated artifacts. The timestamp invalidates stale models.
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def _read_artifact(path: Path, modified_ns: int) -> pd.DataFrame | dict:
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path)


def artifact(path: Path) -> pd.DataFrame | dict:
    return _read_artifact(path, path.stat().st_mtime_ns)


def report_table(name: str) -> pd.DataFrame:
    return artifact(EVIDENCE / "tables" / f"{name}.csv")


def run_schema(run: Path, metadata: dict | None = None) -> dict:
    """Align the exported input schema to the fitted run's feature order."""
    schema = artifact(run / INPUT_SCHEMA_FILE)
    if metadata is None:
        metadata = artifact(run / RUN_METADATA_FILE)
    exported = schema["feature_names"]
    trained = metadata.get("feature_cols", exported)
    if len(exported) != len(trained) or len(set(trained)) != len(trained) or set(exported) != set(trained):
        raise ValueError("The input schema and training metadata list different features. Use files from the same run.")
    return {**schema, "feature_names": trained}


def pipeline_for(run: Path, model_id: str):
    if model_id not in AUDIT_MODELS:
        raise ValueError("Choose a model from the available suite.")
    path = run / MODELS_SUBDIR / f"{model_id}.joblib"
    pipeline = load_pipeline(path, path.stat().st_mtime_ns)
    expected = getattr(pipeline, "feature_names_in_", None)
    if expected is not None and list(expected) != run_schema(run)["feature_names"]:
        raise ValueError(f"The saved input schema is out of order for {DISPLAY_NAMES[model_id]}. Use files from the same run.")
    return pipeline


def threshold_view(scores: np.ndarray, cutoff: float) -> pd.DataFrame:
    """Keep the exact binary flag and add a triage label for the interface."""
    flagged = scores >= cutoff
    high = flagged & (scores >= min(1.0, cutoff + 0.10))
    return pd.DataFrame({
        "row": np.arange(1, len(scores) + 1),
        "score": scores,
        "flag_at_threshold": flagged,
        "decision": np.select([high, flagged], ["Decline suggested", "Flag for review"], default="Pass screen"),
        "risk_category": np.select([high, flagged], ["High", "Medium"], default="Low"),
    })


def scores_in_batches(inputs: pd.DataFrame, pipeline, progress, batch_size: int = 1000) -> np.ndarray:
    from loan_default.models import positive_scores

    pieces = []
    for start in range(0, len(inputs), batch_size):
        stop = min(start + batch_size, len(inputs))
        pieces.append(positive_scores(pipeline, inputs.iloc[start:stop]))
        progress(stop / len(inputs))
    return np.concatenate(pieces)


def policy_grid(grid: pd.DataFrame, model: str, ratio: int) -> pd.DataFrame:
    rows = grid.loc[(grid.model_id == model) & (grid.ratio == ratio)].sort_values("threshold")
    if rows.empty:
        raise ValueError("Validation cost data is unavailable for this model and ratio.")
    return rows


def validation_cost(grid: pd.DataFrame, model: str, ratio: int, cutoff: float) -> float:
    rows = policy_grid(grid, model, ratio)
    nearest = rows.threshold.sub(cutoff).abs().idxmin()
    return float(rows.at[nearest, "cost_per_1000"])


FIELD_RULES = {
    "NAME_CONTRACT_TYPE": ("Loan details", "Contract type", None, None, "Select the Home Credit contract category."),
    "AMT_INCOME_TOTAL": ("Borrower profile", "Annual income", 0.0, None, "Annual income in the source units. Leave blank if unknown."),
    "DAYS_EMPLOYED": ("Borrower profile", "Employment days", -45000.0, 0.0, "Days relative to application. Use a negative number for a past start date."),
    "NAME_INCOME_TYPE": ("Borrower profile", "Income type", None, None, "Select the applicant’s main income category."),
    "CNT_FAM_MEMBERS": ("Borrower profile", "Household size", 0.0, None, "Number of family members recorded with the application."),
    "AMT_REQ_CREDIT_BUREAU_YEAR": ("Credit history", "Bureau inquiries · year", 0.0, None, "Count from the dataset’s annual pre-application window."),
    "AMT_REQ_CREDIT_BUREAU_MON": ("Credit history", "Bureau inquiries · month", 0.0, None, "Count from the dataset’s monthly pre-application window."),
}


def validate_fields(inputs: pd.DataFrame) -> None:
    for name, (_, label, lower, upper, _) in FIELD_RULES.items():
        if name not in inputs or (lower is None and upper is None):
            continue
        values = inputs[name]
        invalid = (lower is not None and values.lt(lower).any()) or (upper is not None and values.gt(upper).any())
        if invalid:
            limit = f"between {lower:g} and {upper:g}" if upper is not None else f"at least {lower:g}"
            raise ValueError(f"{label} must be {limit} or blank.")


def local_explanation(inputs: pd.DataFrame, sample: pd.DataFrame, pipeline, model_id: str) -> tuple[pd.DataFrame, str]:
    if model_id == "xgboost":
        from xgboost import DMatrix

        encoded = pipeline[0].transform(inputs)
        booster = pipeline["classifier"].get_booster()
        values = booster.predict(DMatrix(encoded, nthread=2), pred_contribs=True)[0, :-1]
        return pd.DataFrame({"feature": pipeline[0].get_feature_names_out(), "impact": values}), "TreeSHAP · contribution to model log-odds"
    from loan_default.models import positive_scores

    names = inputs.columns
    variants = pd.concat([inputs] * len(names), ignore_index=True)
    for i, name in enumerate(names):
        variants.at[i, name] = sample.at[0, name]
    values = 100 * (positive_scores(pipeline, inputs)[0] - positive_scores(pipeline, variants))
    return pd.DataFrame({"feature": names, "impact": values}), "One-at-a-time replacement with the example value · percentage points"


@st.cache_data(show_spinner=False)
def comparison_curves(path: Path, modified_ns: int) -> pd.DataFrame:
    """Draw a compact view of held-out curves, including their endpoints."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    rows = []
    predictions = pd.read_csv(path, usecols=["model_id", "score", "y_true"])
    for name, scores in predictions.groupby("model_id", sort=False):
        fpr, tpr, _ = roc_curve(scores.y_true, scores.score)
        precision, recall, _ = precision_recall_curve(scores.y_true, scores.score)
        for metric, x, y in (("ROC", fpr, tpr), ("Precision–recall", recall, precision)):
            sample = np.linspace(0, len(x) - 1, min(320, len(x)), dtype=int)
            rows.append(pd.DataFrame({"curve": metric, "model": DISPLAY_NAMES[name], "x": x[sample],
                                      "y": y[sample], "order": np.arange(len(sample))}))
    return pd.concat(rows, ignore_index=True)


def feature_weights(pipeline) -> pd.DataFrame:
    """Use native estimator importance or absolute encoded logistic coefficients."""
    estimator = pipeline["classifier"]
    names = pipeline[0].get_feature_names_out()
    if hasattr(estimator, "coef_"):
        weights = estimator.coef_[0]
        if "pca" in pipeline.named_steps:
            weights = weights @ pipeline["pca"].projector_.components_
        weights = np.abs(weights)
    else:
        weights = estimator.feature_importances_
    return pd.DataFrame({"feature": names, "importance": weights}).nlargest(12, "importance")


def grouped_shap(pipeline, inputs: pd.DataFrame, example: pd.DataFrame) -> pd.DataFrame:
    """Compute exact baseline Shapley over five encoded inputs and one remaining group."""
    from loan_default.models import positive_scores

    transformer = pipeline[0]
    names = transformer.get_feature_names_out()
    important = feature_weights(pipeline).feature.head(5).tolist()
    features = [int(np.flatnonzero(names == name)[0]) for name in important]
    groups = [np.array([i]) for i in features]
    groups.append(np.setdiff1d(np.arange(len(names)), features))
    values = transformer.transform(inputs)
    baseline = transformer.transform(example)[0]
    n = len(groups)
    subsets = np.arange(2**n)
    repeated = np.broadcast_to(baseline, (len(subsets), len(values), len(names))).copy()
    for bit, indices in enumerate(groups):
        present = np.flatnonzero(subsets & (1 << bit))
        repeated[np.ix_(present, np.arange(len(values)), indices)] = values[:, indices]
    estimator = pipeline[1:]
    scores = positive_scores(estimator, repeated.reshape(-1, len(names))).reshape(len(subsets), len(values))
    effects = []
    for bit in range(n):
        absent = [int(i) for i in subsets if not i & (1 << bit)]
        impact = sum((scores[i | (1 << bit)] - scores[i]) / (n * comb(n - 1, i.bit_count())) for i in absent)
        effects.append(float(100 * np.abs(impact).mean()))
    return pd.DataFrame({"feature": [*important, "Other encoded inputs"], "impact": effects})


@st.cache_data(show_spinner=False)
def grouped_summary(run: Path, model: str, data: Path, data_ns: int, model_ns: int) -> pd.DataFrame:
    schema = run_schema(run)
    sample = pd.read_csv(data, usecols=schema["feature_names"]).sample(n=24, random_state=42)
    return grouped_shap(pipeline_for(run, model), prepare_inputs(sample, schema),
                        prepare_inputs(demo_row(schema), schema))
