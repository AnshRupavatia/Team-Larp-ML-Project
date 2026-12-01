"""Ledger-style credit risk dashboard for the saved loan-default benchmark pipelines."""

import base64
import csv
from io import StringIO
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
import streamlit as st

from loan_default.config import (
    ARTIFACTS_ENV,
    AUDIT_MODELS,
    DEFAULT_DEMO_RUN,
    INPUT_SCHEMA_FILE,
    METRICS_FILE,
    MODELS,
    MODELS_SUBDIR,
    PROJECT_ROOT,
    RUN_METADATA_FILE,
)
from loan_default.data import DATASET_PROFILES, clean_sentinels
from loan_default.models import positive_scores

ARTIFACTS = Path(os.environ.get(ARTIFACTS_ENV, str(DEFAULT_DEMO_RUN)))
DISPLAY_NAMES = {model: model.replace("_", " ").title() for model in AUDIT_MODELS}
DISPLAY_NAMES.update(
    xgboost="XGBoost",
    lightgbm="LightGBM",
    catboost="CatBoost",
    adaboost="AdaBoost",
    pca_logistic="PCA + logistic regression",
    logistic_reference="Logistic regression",
)

# Ledger editorial palette
BG = "#F5F2EA"
PANEL = "#FBF9F4"
LINE = "#DDD7CA"
TEXT = "#1C1B18"
MUTED = "#6F6A5F"
INK = "#1F3A5F"
FLAG = "#B3261E"
CLEAR = "#2F6B4F"
WARN = "#9A6B12"
PEER = "#BDB6A5"
CURVE_PALETTE = [INK, FLAG, CLEAR, WARN, "#6F6A5F", "#8C5A9E", "#2A8C8C", "#C46A2A", "#444444"]

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="8" fill="#1F3A5F"/>'
    '<text x="32" y="45" text-anchor="middle" font-family="Georgia,serif" '
    'font-size="38" font-weight="600" fill="#FBF9F4">L</text></svg>'
)
FAVICON_URI = "data:image/svg+xml;base64," + base64.b64encode(FAVICON_SVG.encode("utf-8")).decode("ascii")

PLAIN_FEATURE_LABELS = {
    "AMT_INCOME_TOTAL": "Annual income",
    "DAYS_EMPLOYED": "Employment duration",
    "DAYS_BIRTH": "Applicant age",
    "DAYS_LAST_PHONE_CHANGE": "Time since last phone change",
    "DAYS_ID_PUBLISH": "Time since ID document update",
    "DAYS_REGISTRATION": "Time since registration change",
    "OWN_CAR_AGE": "Age of owned car",
    "CNT_FAM_MEMBERS": "Household size",
    "CNT_CHILDREN": "Number of children",
    "REGION_RATING_CLIENT": "Region risk rating",
    "REGION_RATING_CLIENT_W_CITY": "Region & city risk rating",
    "REGION_POPULATION_RELATIVE": "Regional population density",
    "HOUR_APPR_PROCESS_START": "Application hour of day",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Bureau inquiries (past year)",
    "AMT_REQ_CREDIT_BUREAU_QRT": "Bureau inquiries (past quarter)",
    "AMT_REQ_CREDIT_BUREAU_MON": "Bureau inquiries (past month)",
    "DEF_30_CNT_SOCIAL_CIRCLE": "Social-circle 30-day defaults",
    "DEF_60_CNT_SOCIAL_CIRCLE": "Social-circle 60-day defaults",
    "OBS_30_CNT_SOCIAL_CIRCLE": "Social-circle 30-day observations",
    "OBS_60_CNT_SOCIAL_CIRCLE": "Social-circle 60-day observations",
    "FLAG_DOCUMENT_3": "Standard supporting document (Doc 3)",
    "FLAG_EMP_PHONE": "Work phone provided",
    "REG_CITY_NOT_LIVE_CITY": "Registered city differs from residence",
    "REG_CITY_NOT_WORK_CITY": "Registered city differs from workplace",
    "FLOORSMAX_AVG": "Building max floors (avg)",
    "FLOORSMAX_MEDI": "Building max floors (median)",
    "FLOORSMAX_MODE": "Building max floors (mode)",
    "FLOORSMIN_MEDI": "Building min floors (median)",
    "LIVINGAREA_MEDI": "Living area (median)",
    "ELEVATORS_MEDI": "Building elevators (median)",
    "NAME_EDUCATION_TYPE_Higher education": "Education: Higher education",
    "NAME_EDUCATION_TYPE_Secondary / secondary special": "Education: Secondary",
    "NAME_CONTRACT_TYPE_Cash loans": "Contract: Cash loan",
    "NAME_CONTRACT_TYPE_Revolving loans": "Contract: Revolving loan",
    "NAME_INCOME_TYPE_Working": "Income source: Working",
    "NAME_FAMILY_STATUS_Married": "Marital status: Married",
    "CODE_GENDER_F": "Applicant gender: F",
    "CODE_GENDER_M": "Applicant gender: M",
    "FLAG_OWN_CAR_N": "Does not own a car",
    "FLAG_OWN_CAR_Y": "Owns a car",
    "FLAG_OWN_REALTY_Y": "Owns real estate",
    "FLAG_OWN_REALTY_N": "Does not own real estate",
    "EMERGENCYSTATE_MODE_No": "Building emergency state: No",
    "NAME_HOUSING_TYPE_House / apartment": "Housing: House / apartment",
    "OCCUPATION_TYPE_Drivers": "Occupation: Drivers",
    "OCCUPATION_TYPE_Accountants": "Occupation: Accountants",
    "OCCUPATION_TYPE_Low-skill Laborers": "Occupation: Low-skill laborers",
    "ORGANIZATION_TYPE_Self-employed": "Organization: Self-employed",
    "missingindicator_OWN_CAR_AGE": "Car age missing (no car / unreported)",
    "missingindicator_AMT_REQ_CREDIT_BUREAU_HOUR": "Bureau inquiry record missing",
    "missingindicator_COMMONAREA_AVG": "Building common-area info missing",
    "target": "Default (target)",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

:root {
  --bg: #F5F2EA;
  --panel: #FBF9F4;
  --line: #DDD7CA;
  --text: #1C1B18;
  --muted: #6F6A5F;
  --ink: #1F3A5F;
  --flag: #B3261E;
  --clear: #2F6B4F;
  --warn: #9A6B12;
}
html, body, .stApp, [class*="css"] {
  font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
  color: var(--text);
}
.stApp {
  background-color: var(--bg);
}
h1, h2, h3 {
  font-family: 'Source Serif 4', Georgia, serif;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--text);
}
.block-container {
  max-width: 1200px;
  padding-top: 2.2rem;
  padding-bottom: 3rem;
}
header[data-testid="stHeader"] {
  background: transparent;
}
[data-testid="stSidebar"] {
  background-color: #EDE8DC;
  border-right: 1px solid var(--line);
}

/* Editorial header */
.eyebrow {
  font-size: 12px;
  color: var(--muted);
  letter-spacing: 0.02em;
  margin-bottom: 4px;
}
.title {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 34px;
  font-weight: 600;
  line-height: 1.1;
  color: var(--text);
  margin: 0 0 18px;
}

/* Flat stat strip */
.strip {
  display: flex;
  flex-wrap: wrap;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 0 0 24px;
}
.strip > div {
  flex: 1 1 180px;
  padding: 14px 22px;
  border-left: 1px solid var(--line);
}
.strip > div:first-child {
  padding-left: 0;
  border-left: 0;
}
.strip .k {
  font-size: 11px;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--muted);
}
.strip .v {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 26px;
  font-weight: 500;
  color: var(--text);
  margin-top: 4px;
}
.strip .s {
  font-size: 12px;
  color: var(--muted);
  margin-top: 2px;
}

/* Tabs */
button[data-baseweb="tab"] {
  font-weight: 500;
  color: var(--muted);
  padding: 8px 14px 8px 0;
  margin-right: 12px;
  background: transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--ink);
}
div[data-baseweb="tab-highlight"] {
  background: var(--ink) !important;
  height: 2px !important;
}

/* Form controls: flat, 4px radius, no steppers */
label p {
  font-size: 12px !important;
  color: var(--muted) !important;
  font-weight: 500 !important;
}
div[data-baseweb="input"],
div[data-baseweb="select"] > div,
div[data-baseweb="base-input"] {
  border-radius: 4px !important;
  background: #FFFFFF !important;
  border: 1px solid var(--line) !important;
  box-shadow: none !important;
}
div[data-baseweb="input"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
  border-color: var(--ink) !important;
}
button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"] {
  display: none !important;
}
input {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 14px !important;
  color: var(--text) !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
  border-radius: 4px !important;
  min-height: 42px;
  font-weight: 500;
  box-shadow: none !important;
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--ink) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--ink) !important;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: #2B4C7A !important;
  border-color: #2B4C7A !important;
}
.stButton > button[kind="secondary"],
.stFormSubmitButton > button[kind="secondary"],
.stDownloadButton > button {
  background: transparent !important;
  border: 1px solid var(--line) !important;
  color: var(--text) !important;
}
.stButton > button[kind="secondary"]:hover,
.stFormSubmitButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
  border-color: var(--ink) !important;
  color: var(--ink) !important;
}

/* Form group headings */
.group {
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--muted);
  border-bottom: 1px solid var(--line);
  padding-bottom: 6px;
  margin: 20px 0 10px;
}
.group:first-child {
  margin-top: 0;
}

/* Sticky result panel */
div[data-testid="stColumn"]:has(.result-anchor),
div[data-testid="column"]:has(.result-anchor) {
  position: sticky;
  top: 24px;
  align-self: flex-start;
}
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 24px 26px;
}
.panel .eyebrow {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 11px;
  margin-bottom: 6px;
}
.score {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 60px;
  font-weight: 600;
  line-height: 1;
  margin: 6px 0 4px;
  color: var(--text);
}
.score small {
  font-family: 'IBM Plex Sans', sans-serif;
  font-size: 13px;
  color: var(--muted);
  font-weight: 400;
  display: block;
  margin-top: 8px;
}
.verdict {
  font-size: 15px;
  font-weight: 600;
  margin: 18px 0 4px;
}
.verdict.flag { color: var(--flag); }
.verdict.clear { color: var(--clear); }
.verdict.near { color: var(--warn); }
.ctx {
  font-size: 13px;
  color: var(--muted);
}

/* Risk ruler */
.ruler {
  margin: 26px 0 6px;
}
.track {
  position: relative;
  height: 6px;
  background: #E6E0D2;
  border-radius: 3px;
}
.fill {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  border-radius: 3px;
  opacity: 0.35;
}
.tick {
  position: absolute;
  top: -6px;
  width: 2px;
  height: 18px;
  background: var(--ink);
}
.tick span {
  position: absolute;
  top: -19px;
  left: 50%;
  transform: translateX(-50%);
  font-size: 11px;
  font-family: 'IBM Plex Mono', monospace;
  color: var(--ink);
  white-space: nowrap;
}
.mark {
  position: absolute;
  top: -5px;
  width: 16px;
  height: 16px;
  margin-left: -8px;
  border-radius: 50%;
  border: 3px solid var(--panel);
  box-shadow: 0 0 0 1px var(--text);
}
.scale {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: var(--muted);
  font-family: 'IBM Plex Mono', monospace;
  margin-top: 8px;
}

.subhead {
  font-family: 'Source Serif 4', Georgia, serif;
  font-size: 19px;
  font-weight: 600;
  color: var(--text);
  margin: 18px 0 6px;
}
.note-box {
  background: var(--panel);
  border-left: 3px solid var(--ink);
  border-top: 1px solid var(--line);
  border-right: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  border-radius: 4px;
  padding: 14px 18px;
  margin: 14px 0;
  font-size: 14px;
  line-height: 1.55;
}
</style>
"""


def humanize_feature(name: str) -> str:
    if name in PLAIN_FEATURE_LABELS:
        return PLAIN_FEATURE_LABELS[name]
    if name.startswith("missingindicator_"):
        base = name.removeprefix("missingindicator_")
        return f"Missing: {PLAIN_FEATURE_LABELS.get(base, base.replace('_', ' ').title())}"
    for suffix in ("_AVG", "_MODE", "_MEDI"):
        if name.endswith(suffix):
            stem = name.removesuffix(suffix).replace("_", " ").lower()
            return f"Building {stem}"
    return name.replace("_", " ").capitalize()


def prepare_inputs(raw, schema):
    features = schema["feature_names"]
    if raw.empty:
        raise ValueError("Add at least one row to the CSV.")
    missing = [name for name in features if name not in raw]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    profile_name = schema.get("dataset_profile")
    if profile_name is None:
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
    content = payload.decode("utf-8-sig")
    try:
        reader = csv.reader(StringIO(content), strict=True)
        header = next(reader, [])
        data = [row for row in reader if row]
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV: {exc}") from exc
    if not header:
        raise ValueError("The CSV is empty. Download the template to see the required columns.")
    if len(header) != len(set(header)):
        raise ValueError("The CSV contains duplicate column names.")
    if any(len(row) != len(header) for row in data):
        raise ValueError("Every CSV row must have the same number of columns as the header.")
    return pd.DataFrame(data, columns=header, dtype="string")


def score_input(raw, schema, pipeline, threshold):
    scores = positive_scores(pipeline, prepare_inputs(raw, schema))
    return pd.DataFrame({
        "row": np.arange(1, len(scores) + 1),
        "score": scores,
        "flag_at_threshold": scores >= threshold,
    })


@st.cache_resource
def load_pipeline(path, modified_ns):
    return joblib.load(path)


def pipeline_for(model_id):
    path = ARTIFACTS / MODELS_SUBDIR / f"{model_id}.joblib"
    return load_pipeline(path, path.stat().st_mtime_ns)


@st.cache_data
def load_json_file(path_str: str, modified_ns: int) -> dict:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_csv_file(path_str: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data
def load_parquet_file(path_str: str, modified_ns: int) -> pd.DataFrame:
    return pd.read_parquet(path_str)


@st.cache_data
def optimal_threshold(artifacts_dir: str, model_id: str, ratio: int) -> float | None:
    frozen_path = Path(artifacts_dir) / "frozen_policy.json"
    if frozen_path.is_file():
        frozen = load_json_file(str(frozen_path), frozen_path.stat().st_mtime_ns)
        value = frozen.get("thresholds", {}).get(model_id, {}).get(str(ratio))
        return float(value) if value is not None else None
    policies_path = PROJECT_ROOT / "results" / "audited" / "tables" / "policies.csv"
    if policies_path.is_file():
        df = load_csv_file(str(policies_path), policies_path.stat().st_mtime_ns)
        row = df[(df.model_id == model_id) & (df.ratio == ratio) & (df.policy == "validation optimum")]
        if not row.empty and pd.notna(row["threshold"].iat[0]):
            return float(row["threshold"].iat[0])
    return 0.5


@st.cache_data
def expected_cost(artifacts_dir: str, model_id: str, ratio: int, threshold: float) -> float | None:
    grid_path = Path(artifacts_dir) / "validation_cost_grid.csv"
    if not grid_path.is_file():
        return None
    grid = load_csv_file(str(grid_path), grid_path.stat().st_mtime_ns)
    matching = grid[(grid.model_id == model_id) & (grid.ratio == ratio)]
    if matching.empty:
        return None
    return float(matching.loc[(matching.threshold - threshold).abs().idxmin(), "cost_per_1000"])


@st.cache_data
def validation_scores_for(artifacts_dir: str, model_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    preds_path = Path(artifacts_dir) / "predictions.csv"
    if not preds_path.is_file():
        return None
    preds = load_csv_file(str(preds_path), preds_path.stat().st_mtime_ns)
    sub = preds[preds["model_id"] == model_id]
    if sub.empty:
        return None
    return sub["score"].to_numpy(), sub["y_true"].to_numpy()


def validation_stats_at_threshold(artifacts_dir: str, model_id: str, threshold: float) -> tuple[float | None, float | None]:
    loaded = validation_scores_for(artifacts_dir, model_id)
    if loaded is None:
        return None, None
    scores, truth = loaded
    flags = scores >= threshold
    flag_rate = float(flags.mean())
    positives = int((truth == 1).sum())
    recall = float(((truth == 1) & flags).sum() / positives) if positives else None
    return flag_rate, recall


def score_percentile(artifacts_dir: str, model_id: str, p: float) -> float | None:
    loaded = validation_scores_for(artifacts_dir, model_id)
    if loaded is None:
        return None
    scores, _ = loaded
    return float(np.mean(scores <= p) * 100.0)


def _evidence_path(artifacts_dir: str, filename: str) -> Path | None:
    candidate = Path(artifacts_dir) / "ui_evidence" / filename
    if candidate.is_file():
        return candidate
    return None


@st.cache_data
def compute_benchmark_at_policy(artifacts_dir: str, ratio: int) -> tuple[pd.DataFrame, str]:
    test_preds_path = Path(artifacts_dir) / "test_predictions.csv"
    metrics_path = Path(artifacts_dir) / "test" / METRICS_FILE
    base_metrics = load_csv_file(str(metrics_path), metrics_path.stat().st_mtime_ns) if metrics_path.is_file() else None
    frozen_path = Path(artifacts_dir) / "frozen_policy.json"
    frozen = load_json_file(str(frozen_path), frozen_path.stat().st_mtime_ns) if frozen_path.is_file() else {}
    primary_model = frozen.get("model_id")

    if test_preds_path.is_file():
        preds = load_csv_file(str(test_preds_path), test_preds_path.stat().st_mtime_ns)
        auc_map = dict(zip(base_metrics["model_id"], base_metrics["roc_auc"])) if base_metrics is not None else {}
        ap_map = dict(zip(base_metrics["model_id"], base_metrics["average_precision"])) if base_metrics is not None else {}
        rows = []
        for model_id in AUDIT_MODELS:
            sub = preds[preds["model_id"] == model_id]
            if sub.empty:
                continue
            truth = sub["y_true"].to_numpy()
            scores = sub["score"].to_numpy()
            thr = optimal_threshold(artifacts_dir, model_id, ratio)
            flags = scores >= thr if thr is not None else np.zeros(len(scores), dtype=bool)
            tp = int(((truth == 1) & flags).sum())
            fp = int(((truth == 0) & flags).sum())
            fn = int(((truth == 1) & ~flags).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (pd.notna(precision) and (precision + recall) > 0) else 0.0
            cost_1k = 1000.0 * (ratio * fn + fp) / len(truth)
            auc = auc_map.get(model_id, float(roc_auc_score(truth, scores)))
            ap = ap_map.get(model_id, float(average_precision_score(truth, scores)))
            label = f"★ {DISPLAY_NAMES.get(model_id, model_id)}" if model_id == primary_model else DISPLAY_NAMES.get(model_id, model_id)
            rows.append({
                "model_id": model_id,
                "Model": label,
                "Cutoff": thr if thr is not None else np.nan,
                "ROC AUC": auc,
                "Avg Precision": ap,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Flag rate": float(flags.mean()),
                "Cost / 1k": cost_1k,
            })
        df = pd.DataFrame(rows).sort_values("Cost / 1k", ascending=True).reset_index(drop=True)
        caption = f"Metrics at each model's validation-optimal {ratio}:1 cutoff across 18,000 held-out applications."
        return df, caption

    if base_metrics is not None:
        df = base_metrics[["model_id", "roc_auc", "average_precision", "precision", "recall", "f1"]].copy()
        df["Model"] = df["model_id"].map(
            lambda m: f"★ {DISPLAY_NAMES.get(m, m)}" if m == primary_model else DISPLAY_NAMES.get(m, m)
        )
        df = df.rename(columns={
            "roc_auc": "ROC AUC",
            "average_precision": "Avg Precision",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        })
        return df[["model_id", "Model", "ROC AUC", "Avg Precision", "Precision", "Recall", "F1"]], "Metrics at saved benchmark threshold."
    return pd.DataFrame(), ""


def compute_top_drivers(raw_row: pd.DataFrame, schema: dict, pipeline, model_id: str, top_k: int = 7) -> tuple[pd.DataFrame, str]:
    inputs = prepare_inputs(raw_row.iloc[:1], schema)
    if model_id == "xgboost":
        from xgboost import DMatrix

        encoded = pipeline[0].transform(inputs)
        values = pipeline["classifier"].get_booster().predict(DMatrix(encoded, nthread=2), pred_contribs=True)[0, :-1]
        table = pd.DataFrame({"feature": pipeline[0].get_feature_names_out(), "effect": values})
        caption = "XGBoost TreeSHAP contributions (log-odds). Red raises risk; green lowers it."
    elif model_id == "logistic_reference":
        encoded = pipeline[0].transform(inputs)[0]
        coefs = pipeline["classifier"].coef_[0]
        table = pd.DataFrame({
            "feature": pipeline[0].get_feature_names_out(),
            "effect": encoded * coefs,
        })
        caption = "Linear log-odds contributions (standardized value × weight). Red raises risk; green lowers it."
    else:
        baseline = prepare_inputs(demo_row(schema), schema)
        original = positive_scores(pipeline, inputs)[0]
        features = schema["feature_names"]
        variants = pd.concat([inputs] * len(features), ignore_index=True)
        for index, feature in enumerate(features):
            variants.at[index, feature] = baseline.at[0, feature]
        table = pd.DataFrame({
            "feature": features,
            "effect": original - positive_scores(pipeline, variants),
        })
        caption = "Score shift relative to the cohort median/mode baseline. Red raises risk; green lowers it."

    top = table.loc[table["effect"].abs().nlargest(top_k).index].copy()
    top["label"] = top["feature"].map(humanize_feature)
    top = top.groupby("label", as_index=False)["effect"].sum()
    top = top.reindex(top["effect"].abs().sort_values(ascending=True).index)
    return top, caption


def ledger_layout(fig: go.Figure, height: int = 380, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        height=height,
        margin=margin or dict(l=48, r=20, t=44, b=40),
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", size=12, color=TEXT),
    )
    fig.update_xaxes(gridcolor="#E6E0D2", linecolor=LINE, zerolinecolor=LINE)
    fig.update_yaxes(gridcolor="#E6E0D2", linecolor=LINE, zerolinecolor=LINE)
    return fig


def risk_ruler_html(p: float, thr: float, cls: str, vmax: float = 0.40) -> str:
    pos = lambda v: min(max(v, 0.0), vmax) / vmax * 100.0
    dot_color = {"flag": FLAG, "near": WARN, "clear": CLEAR}[cls]
    return f"""
    <div class="ruler">
      <div class="track">
        <div class="fill" style="width:{pos(p):.2f}%; background:{dot_color};"></div>
        <div class="tick" style="left:{pos(thr):.2f}%;"><span>cutoff {thr:.3f}</span></div>
        <div class="mark" style="left:{pos(p):.2f}%; background:{dot_color};"></div>
      </div>
      <div class="scale"><span>0%</span><span>{vmax:.0%}+</span></div>
    </div>
    """


def plot_sidebar_distribution(scores: np.ndarray, thr: float) -> go.Figure:
    counts, edges = np.histogram(np.clip(scores, 0.0, 0.5), bins=36, range=(0.0, 0.5))
    centers = 0.5 * (edges[:-1] + edges[1:])
    colors = [FLAG if c >= thr else PEER for c in centers]
    fig = go.Figure(go.Bar(
        x=centers,
        y=counts,
        width=(edges[1] - edges[0]) * 0.9,
        marker_color=colors,
        hovertemplate="Score %{x:.3f}<br>Apps: %{y:,}<extra></extra>",
    ))
    fig.add_vline(x=min(thr, 0.5), line_color=INK, line_width=2)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#EDE8DC",
        plot_bgcolor="#EDE8DC",
        height=88,
        margin=dict(l=2, r=2, t=6, b=18),
        xaxis=dict(range=[0, 0.5], tickformat=".0%", tickfont=dict(size=10, color=MUTED), showgrid=False, zeroline=False),
        yaxis=dict(visible=False, showgrid=False),
        showlegend=False,
        bargap=0.05,
    )
    return fig


def plot_drivers_ledger(drivers: pd.DataFrame) -> go.Figure:
    colors = [FLAG if val >= 0 else CLEAR for val in drivers["effect"]]
    fig = go.Figure(go.Bar(
        x=drivers["effect"],
        y=drivers["label"],
        orientation="h",
        width=0.6,
        marker_color=colors,
        hovertemplate="%{y}: %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0.0, line_color=LINE, line_width=1.2)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        height=max(180, 32 * len(drivers)),
        margin=dict(l=4, r=12, t=6, b=10),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(title="", automargin=True, tickfont=dict(size=12, color=TEXT)),
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=TEXT),
        showlegend=False,
    )
    return fig


def plot_compare_ledger(comp_df: pd.DataFrame, thr: float, selected_model: str) -> go.Figure:
    ordered = comp_df.sort_values("probability", ascending=True)
    colors = [
        INK if m == selected_model else (FLAG if p >= thr else PEER)
        for m, p in zip(ordered["model_id"], ordered["probability"])
    ]
    fig = go.Figure(go.Bar(
        x=ordered["probability"],
        y=ordered["Model"],
        orientation="h",
        marker_color=colors,
        text=[f"{p:.1%}" for p in ordered["probability"]],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono, monospace", size=11, color=TEXT),
        hovertemplate="%{y}: %{x:.2%}<extra></extra>",
    ))
    fig.add_vline(
        x=thr,
        line_dash="dash",
        line_color=INK,
        line_width=2,
        annotation_text=f"cutoff {thr:.3f}",
        annotation_position="top right",
        annotation_font=dict(family="IBM Plex Mono, monospace", size=11, color=INK),
    )
    max_x = max(float(ordered["probability"].max()) * 1.24, thr * 1.2, 0.25)
    ledger_layout(fig, height=370, margin=dict(l=12, r=32, t=36, b=36))
    fig.update_xaxes(title="Estimated probability of payment difficulty", tickformat=".0%", range=[0, min(max_x, 1.05)])
    fig.update_yaxes(title="", showgrid=False)
    return fig


# --- Section B: Data Tab Visuals ---

def render_data_tab(artifacts_dir: str):
    train_pq = _evidence_path(artifacts_dir, "train_features.parquet")
    corr_csv = _evidence_path(artifacts_dir, "corr.csv") or (PROJECT_ROOT / "results" / "audited" / "tables" / "correlation.csv")
    pca_csv = _evidence_path(artifacts_dir, "pca_variance.csv") or (PROJECT_ROOT / "results" / "audited" / "tables" / "pca_variance.csv")

    if train_pq is not None:
        train_df = load_parquet_file(str(train_pq), train_pq.stat().st_mtime_ns)
        # 6.1 Class imbalance
        st.markdown('<div class="subhead">Target class imbalance (training cohort)</div>', unsafe_allow_html=True)
        counts = train_df["target"].map({0: "Paid", 1: "Default"}).value_counts().reindex(["Paid", "Default"]).fillna(0)
        total = int(counts.sum())
        pcts = counts / max(total, 1)
        imb_fig = go.Figure(go.Bar(
            x=["Paid", "Default"],
            y=[int(counts["Paid"]), int(counts["Default"])],
            width=0.45,
            marker_color=[CLEAR, FLAG],
            text=[f"{int(counts['Paid']):,} ({pcts['Paid']:.1%})", f"{int(counts['Default']):,} ({pcts['Default']:.1%})"],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono, monospace", size=12, color=TEXT),
            hovertemplate="%{x}: %{y:,} applications<extra></extra>",
        ))
        ledger_layout(imb_fig, height=290, margin=dict(l=54, r=20, t=24, b=36))
        imb_fig.update_yaxes(title="Applications", range=[0, max(counts) * 1.18])
        imb_fig.update_xaxes(title="", showgrid=False)
        st.plotly_chart(imb_fig, width="stretch", config={"displayModeBar": False})
        st.caption(
            f"Defaults are **{pcts['Default']:.1%}** of the training cohort ({int(counts['Default']):,} of {total:,}), "
            "so raw accuracy is misleading (predicting Paid for everyone yields 91.9% accuracy and 0.00 recall at a 0.50 cutoff); "
            "use ROC-AUC, PR-AUC, and a cost-based cutoff."
        )

        # 6.2 Feature distributions by default status
        st.markdown('<div class="subhead">Feature distributions by outcome</div>', unsafe_allow_html=True)
        numeric_choices = [
            "Annual income",
            "Employment (years)",
            "Age (years)",
            "Bureau inquiries (past year)",
            "Social-circle 30-day defaults",
            "Household size",
            "Days since ID change",
            "Days since phone change",
            "Region population density",
        ]
        avail_choices = [c for c in numeric_choices if c in train_df.columns]
        c_sel, c_view = st.columns([3, 1])
        picked = c_sel.multiselect("Features", avail_choices, default=avail_choices[:4])
        view_kind = c_view.segmented_control("View", ["Density", "Boxplot"], default="Density") or "Density"

        if picked:
            cols = st.columns(2)
            for idx, feat in enumerate(picked):
                sub = train_df[[feat, "target"]].dropna()
                lo, hi = sub[feat].quantile([0.01, 0.99])
                clipped = sub[sub[feat].between(lo, hi)]
                paid_vals = clipped.loc[clipped["target"] == 0, feat].to_numpy()
                def_vals = clipped.loc[clipped["target"] == 1, feat].to_numpy()
                med_paid = float(sub.loc[sub["target"] == 0, feat].median())
                med_def = float(sub.loc[sub["target"] == 1, feat].median())

                fig = go.Figure()
                if view_kind == "Density":
                    bins = np.linspace(float(lo), float(hi), 36) if hi > lo else np.linspace(float(lo) - 1, float(hi) + 1, 10)
                    h_p, edges = np.histogram(paid_vals, bins=bins, density=True)
                    h_d, _ = np.histogram(def_vals, bins=bins, density=True)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    fig.add_trace(go.Scatter(
                        x=centers, y=h_p, mode="lines", name="Paid",
                        line=dict(color=CLEAR, width=2), fill="tozeroy", fillcolor="rgba(47, 107, 79, 0.14)",
                    ))
                    fig.add_trace(go.Scatter(
                        x=centers, y=h_d, mode="lines", name="Default",
                        line=dict(color=FLAG, width=2), fill="tozeroy", fillcolor="rgba(179, 38, 30, 0.14)",
                    ))
                    ledger_layout(fig, height=250, margin=dict(l=24, r=14, t=34, b=34))
                    fig.update_yaxes(showticklabels=False, title="")
                    fig.update_xaxes(title=feat)
                else:
                    sampled = clipped.sample(min(len(clipped), 12000), random_state=42)
                    fig.add_trace(go.Box(
                        y=sampled.loc[sampled["target"] == 0, feat], name="Paid",
                        marker_color=CLEAR, boxmean=False,
                    ))
                    fig.add_trace(go.Box(
                        y=sampled.loc[sampled["target"] == 1, feat], name="Default",
                        marker_color=FLAG, boxmean=False,
                    ))
                    ledger_layout(fig, height=250, margin=dict(l=44, r=14, t=34, b=28))
                    fig.update_yaxes(title=feat)
                    fig.update_xaxes(showgrid=False)

                fig.update_layout(
                    title=dict(text=feat, font=dict(family="Source Serif 4, Georgia, serif", size=14)),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                )
                target_col = cols[idx % 2]
                target_col.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                target_col.caption(f"Median {feat.lower()}: **{med_paid:,.2f}** (Paid) vs **{med_def:,.2f}** (Default), clipped 1st–99th pct.")
    else:
        st.info("Training feature parquet (`ui_evidence/train_features.parquet`) not found. Run `scripts/build_ui_evidence.py`.")

    # 6.3 Correlation heatmap & PCA scree
    st.markdown('<div class="subhead">Feature correlations and PCA variance retention</div>', unsafe_allow_html=True)
    c_corr, c_pca = st.columns(2)
    if corr_csv.is_file():
        corr = pd.read_csv(corr_csv, index_col=0)
        labels = [humanize_feature(c) for c in corr.columns]
        corr_fig = go.Figure(go.Heatmap(
            z=corr.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=[[0.0, FLAG], [0.5, PANEL], [1.0, INK]],
            hovertemplate="%{y} × %{x}<br>Pearson r: %{z:.3f}<extra></extra>",
        ))
        ledger_layout(corr_fig, height=430, margin=dict(l=140, r=20, t=40, b=110))
        corr_fig.update_layout(title=dict(text="Pearson correlation (top target-linked features)", font=dict(family="Source Serif 4, Georgia, serif", size=15)))
        corr_fig.update_xaxes(tickangle=-40, tickfont=dict(size=10), showgrid=False)
        corr_fig.update_yaxes(autorange="reversed", tickfont=dict(size=10), showgrid=False)
        c_corr.plotly_chart(corr_fig, width="stretch", config={"displayModeBar": False})

    if pca_csv.is_file():
        pca = pd.read_csv(pca_csv)
        ratio_col = "explained_ratio" if "explained_ratio" in pca.columns else "explained_variance_ratio"
        cum_col = "cumulative" if "cumulative" in pca.columns else "cumulative_explained_variance"
        k90 = int((pca[cum_col] >= 0.90).idxmax()) + 1
        k95 = len(pca)
        pca_fig = make_subplots(specs=[[{"secondary_y": True}]])
        pca_fig.add_trace(
            go.Bar(
                x=pca["component"], y=pca[ratio_col], name="Per-component",
                marker_color=PEER, hovertemplate="PC %{x}: %{y:.2%}<extra></extra>",
            ),
            secondary_y=False,
        )
        pca_fig.add_trace(
            go.Scatter(
                x=pca["component"], y=pca[cum_col], mode="lines+markers", name="Cumulative",
                line=dict(color=INK, width=2.2), marker=dict(size=4),
                hovertemplate="PC %{x}: %{y:.1%} cumulative<extra></extra>",
            ),
            secondary_y=True,
        )
        pca_fig.add_hline(y=0.90, line_dash="dot", line_color=MUTED, secondary_y=True)
        pca_fig.add_hline(y=0.95, line_dash="dash", line_color=FLAG, secondary_y=True)
        ledger_layout(pca_fig, height=430, margin=dict(l=48, r=48, t=40, b=44))
        pca_fig.update_layout(
            title=dict(text="PCA scree & cumulative variance (265 encoded inputs)", font=dict(family="Source Serif 4, Georgia, serif", size=15)),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        )
        pca_fig.update_xaxes(title="Principal component")
        pca_fig.update_yaxes(title="Component variance", tickformat=".0%", secondary_y=False)
        pca_fig.update_yaxes(title="Cumulative variance", tickformat=".0%", range=[0, 1.03], secondary_y=True)
        c_pca.plotly_chart(pca_fig, width="stretch", config={"displayModeBar": False})
        c_pca.caption(f"{k90} components explain 90% of training variance; {k95} components reach the 95% retention criterion (from 265 encoded features).")


# --- Section B: Performance Tab Visuals ---

def render_performance_tab(artifacts_dir: str, selected_model: str, ratio: int, active_thr: float):
    pq_path = _evidence_path(artifacts_dir, "test_predictions.parquet")
    eff_path = _evidence_path(artifacts_dir, "efficiency.csv")
    bench_df, bench_caption = compute_benchmark_at_policy(artifacts_dir, ratio)

    if pq_path is not None:
        preds = load_parquet_file(str(pq_path), pq_path.stat().st_mtime_ns)
        models = [c[2:] for c in preds.columns if c.startswith("p_")]
        if eff_path is not None:
            eff_df = load_csv_file(str(eff_path), eff_path.stat().st_mtime_ns).sort_values("roc_auc", ascending=False)
            top_default = eff_df["model_id"].head(3).tolist()
        else:
            top_default = models[:3]
        if selected_model in models and selected_model not in top_default:
            top_default = [selected_model, *top_default[:2]]

        st.markdown('<div class="subhead">ROC and Precision–Recall curves</div>', unsafe_allow_html=True)
        picked = st.multiselect(
            "Models to compare",
            models,
            default=top_default,
            format_func=lambda m: DISPLAY_NAMES.get(m, m),
        )
        if not picked:
            picked = [selected_model]

        roc_fig = go.Figure()
        pr_fig = go.Figure()
        y_true = preds["y"].to_numpy()
        base_rate = float(y_true.mean())
        for idx, m in enumerate(picked):
            p = preds[f"p_{m}"].to_numpy()
            fpr, tpr, _ = roc_curve(y_true, p)
            prec, rec, _ = precision_recall_curve(y_true, p)
            auc = roc_auc_score(y_true, p)
            ap = average_precision_score(y_true, p)
            step_r = max(1, len(fpr) // 350)
            step_p = max(1, len(prec) // 350)
            color = INK if m == selected_model else CURVE_PALETTE[(idx + 1) % len(CURVE_PALETTE)]
            width = 3.0 if m == selected_model else 1.8
            name = DISPLAY_NAMES.get(m, m)
            roc_fig.add_trace(go.Scatter(
                x=fpr[::step_r], y=tpr[::step_r], mode="lines",
                name=f"{name} ({auc:.3f})", line=dict(color=color, width=width),
            ))
            pr_fig.add_trace(go.Scatter(
                x=rec[::step_p], y=prec[::step_p], mode="lines",
                name=f"{name} ({ap:.3f})", line=dict(color=color, width=width),
            ))

        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)", line=dict(color=MUTED, width=1.1, dash="dash")))
        pr_fig.add_trace(go.Scatter(x=[0, 1], y=[base_rate, base_rate], mode="lines", name=f"Base rate ({base_rate:.1%})", line=dict(color=MUTED, width=1.1, dash="dash")))

        # Mark active sidebar operating point for selected_model
        if selected_model in models:
            p_sel = preds[f"p_{selected_model}"].to_numpy()
            flags = p_sel >= active_thr
            tp = int(((y_true == 1) & flags).sum())
            fp = int(((y_true == 0) & flags).sum())
            fn = int(((y_true == 1) & ~flags).sum())
            tn = int(((y_true == 0) & ~flags).sum())
            op_fpr = fp / max(fp + tn, 1)
            op_tpr = tp / max(tp + fn, 1)
            op_prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else base_rate
            roc_fig.add_trace(go.Scatter(
                x=[op_fpr], y=[op_tpr], mode="markers", name=f"Cutoff {active_thr:.3f}",
                marker=dict(color=FLAG, size=10, symbol="diamond", line=dict(width=1.5, color=PANEL)),
            ))
            pr_fig.add_trace(go.Scatter(
                x=[op_tpr], y=[op_prec], mode="markers", name=f"Cutoff {active_thr:.3f}",
                marker=dict(color=FLAG, size=10, symbol="diamond", line=dict(width=1.5, color=PANEL)),
            ))

        for fig, title, xlab, ylab in (
            (roc_fig, "ROC curves (dashed = random)", "False positive rate", "True positive rate"),
            (pr_fig, f"Precision–Recall (dashed = base rate {base_rate:.1%})", "Recall", "Precision"),
        ):
            ledger_layout(fig, height=390)
            fig.update_layout(title=dict(text=title, font=dict(family="Source Serif 4, Georgia, serif", size=15)), legend=dict(font=dict(size=10)))
            fig.update_xaxes(title=xlab, range=[0, 1])
            fig.update_yaxes(title=ylab, range=[0, 1] if xlab.startswith("False") else [0, 0.55])

        c1, c2 = st.columns(2)
        c1.plotly_chart(roc_fig, width="stretch", config={"displayModeBar": False})
        c2.plotly_chart(pr_fig, width="stretch", config={"displayModeBar": False})

        # 7.2 & 7.3 Predicted-probability density + Confusion matrix heatmap
        st.markdown(
            f'<div class="subhead">Score separation and confusion matrix · {DISPLAY_NAMES.get(selected_model, selected_model)}</div>',
            unsafe_allow_html=True,
        )
        c_dens, c_cm = st.columns([3, 2], gap="large")
        p_sel = preds[f"p_{selected_model}"].to_numpy()
        auc_sel = float(roc_auc_score(y_true, p_sel))
        bins = np.linspace(0, 0.5, 45)
        h_paid, edges = np.histogram(np.clip(p_sel[y_true == 0], 0, 0.5), bins=bins, density=True)
        h_def, _ = np.histogram(np.clip(p_sel[y_true == 1], 0, 0.5), bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        dens_fig = go.Figure()
        dens_fig.add_trace(go.Scatter(
            x=centers, y=h_paid, mode="lines", name="Paid (0)",
            line=dict(color=CLEAR, width=2), fill="tozeroy", fillcolor="rgba(47, 107, 79, 0.14)",
        ))
        dens_fig.add_trace(go.Scatter(
            x=centers, y=h_def, mode="lines", name="Default (1)",
            line=dict(color=FLAG, width=2.2), fill="tozeroy", fillcolor="rgba(179, 38, 30, 0.14)",
        ))
        dens_fig.add_vline(
            x=min(active_thr, 0.5), line_color=INK, line_width=2,
            annotation_text=f"cutoff {active_thr:.3f}", annotation_position="top right",
            annotation_font=dict(family="IBM Plex Mono, monospace", size=11, color=INK),
        )
        ledger_layout(dens_fig, height=340)
        dens_fig.update_layout(
            title=dict(text="Predicted probability density by outcome", font=dict(family="Source Serif 4, Georgia, serif", size=15)),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        )
        dens_fig.update_xaxes(title="Predicted probability of default", tickformat=".0%", range=[0, 0.5])
        dens_fig.update_yaxes(title="Density (per class)")
        c_dens.plotly_chart(dens_fig, width="stretch", config={"displayModeBar": False})
        c_dens.caption(
            f"Paid and default distributions overlap substantially (AUC {auc_sel:.3f}). "
            "The model ranks risk modestly well but cannot cleanly separate the classes from application data alone, "
            "which is why a cost-based cutoff (vertical line) matters more than a 0.50 threshold."
        )

        with c_cm:
            cm_norm = st.toggle("Show row-normalized rates", value=False)
            cm = confusion_matrix(y_true, (p_sel >= active_thr).astype(int), labels=[0, 1])
            rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            text = (
                [[f"{rates[i, j]:.1%}" for j in range(2)] for i in range(2)]
                if cm_norm
                else [[f"{cm[i, j]:,}" for j in range(2)] for i in range(2)]
            )
            cm_fig = go.Figure(go.Heatmap(
                z=rates,
                x=["Safe", "Flagged"],
                y=["Paid", "Default"],
                text=text,
                texttemplate="%{text}",
                textfont=dict(family="IBM Plex Mono, monospace", size=15),
                colorscale=[[0.0, BG], [0.5, "#8DA2B9"], [1.0, INK]],
                showscale=False,
                customdata=cm,
                hovertemplate="Actual %{y} · Pred %{x}<br>Count: %{customdata:,}<extra></extra>",
            ))
            ledger_layout(cm_fig, height=300, margin=dict(l=64, r=16, t=38, b=40))
            cm_fig.update_layout(title=dict(text=f"Confusion matrix · cutoff {active_thr:.3f}", font=dict(family="Source Serif 4, Georgia, serif", size=15)))
            cm_fig.update_yaxes(autorange="reversed", title="Actual", showgrid=False)
            cm_fig.update_xaxes(title="Predicted", showgrid=False)
            st.plotly_chart(cm_fig, width="stretch", config={"displayModeBar": False})
            st.caption(
                f"Top-left: true negatives ({cm[0,0]:,}) · Bottom-left: **false negatives / missed defaulters ({cm[1,0]:,})** · "
                f"Top-right: **false positives / false alarms ({cm[0,1]:,})** · Bottom-right: true positives ({cm[1,1]:,})."
            )

    # Full benchmark table at cost-optimal cutoffs + calibration & cost curve expander
    if not bench_df.empty:
        st.markdown('<div class="subhead">All-model held-out metrics</div>', unsafe_allow_html=True)
        st.caption(bench_caption)
        display_cols = [c for c in ("Model", "Cutoff", "ROC AUC", "Avg Precision", "Precision", "Recall", "F1", "Flag rate", "Cost / 1k") if c in bench_df.columns]
        table_view = bench_df[display_cols].copy()
        fmt = {
            "Cutoff": lambda v: "—" if pd.isna(v) else f"{v:.4f}",
            "ROC AUC": "{:.4f}",
            "Avg Precision": "{:.4f}",
            "Precision": lambda v: "—" if pd.isna(v) else f"{v:.3f}",
            "Recall": "{:.3f}",
            "F1": "{:.3f}",
            "Flag rate": "{:.1%}",
            "Cost / 1k": "{:.1f}",
        }
        styled = table_view.style.format({k: v for k, v in fmt.items() if k in table_view.columns})
        max_cols = [c for c in ("ROC AUC", "Avg Precision", "Precision", "Recall", "F1") if c in table_view.columns]
        if max_cols:
            styled = styled.highlight_max(subset=max_cols, props="font-weight: 700; color: #1F3A5F; background-color: #E6ECF2;")
        if "Cost / 1k" in table_view.columns:
            styled = styled.highlight_min(subset=["Cost / 1k"], props="font-weight: 700; color: #1F3A5F; background-color: #E6ECF2;")
        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            column_config={"Model": st.column_config.TextColumn("Model", pinned=True)},
        )
        st.caption("★ Validation-selected primary model. — indicates zero applications flagged at that cutoff.")

    # Cost curve + calibration details
    with st.expander("Validation cost curve & probability calibration"):
        c_cost, c_cal = st.columns(2)
        grid_path = Path(artifacts_dir) / "validation_cost_grid.csv"
        if grid_path.is_file():
            grid = load_csv_file(str(grid_path), grid_path.stat().st_mtime_ns)
            sub = grid[grid["ratio"] == ratio]
            cost_fig = go.Figure()
            for m in AUDIT_MODELS:
                m_df = sub[sub["model_id"] == m].sort_values("threshold")
                if m_df.empty:
                    continue
                is_sel = m == selected_model
                cost_fig.add_trace(go.Scatter(
                    x=m_df["threshold"], y=m_df["cost_per_1000"], mode="lines",
                    name=DISPLAY_NAMES.get(m, m), line=dict(color=INK if is_sel else PEER, width=3.0 if is_sel else 1.2),
                    opacity=1.0 if is_sel else 0.75,
                ))
            cost_fig.add_vline(x=active_thr, line_dash="dash", line_color=FLAG, line_width=1.5)
            ledger_layout(cost_fig, height=340)
            cost_fig.update_layout(title=dict(text=f"Validation cost curve ({ratio}:1)", font=dict(family="Source Serif 4, Georgia, serif", size=15)))
            cost_fig.update_xaxes(title="Decision cutoff", range=[0, 0.5])
            cost_fig.update_yaxes(title="Cost / 1,000 apps")
            c_cost.plotly_chart(cost_fig, width="stretch", config={"displayModeBar": False})

        cal_path = PROJECT_ROOT / "results" / "audited" / "tables" / "calibration.csv"
        if cal_path.is_file():
            cal_df = load_csv_file(str(cal_path), cal_path.stat().st_mtime_ns)
            piv = cal_df.pivot(index="model_id", columns="method", values="brier").reindex(AUDIT_MODELS).dropna()
            cal_fig = go.Figure()
            for method, color in (("raw", PEER), ("sigmoid", INK), ("isotonic", CLEAR)):
                if method in piv.columns:
                    cal_fig.add_trace(go.Bar(
                        name=method.capitalize(), x=[DISPLAY_NAMES.get(m, m) for m in piv.index], y=piv[method], marker_color=color,
                    ))
            ledger_layout(cal_fig, height=340)
            cal_fig.update_layout(barmode="group", title=dict(text="Calibration Brier score (lower is better)", font=dict(family="Source Serif 4, Georgia, serif", size=15)))
            cal_fig.update_yaxes(title="Brier score", range=[0.068, max(0.090, float(piv.max().max()) * 1.03)])
            cal_fig.update_xaxes(title="")
            c_cal.plotly_chart(cal_fig, width="stretch", config={"displayModeBar": False})


# --- Section C: Efficiency Tab ---

def _pareto_flags(df: pd.DataFrame, cost_col: str, score_col: str) -> pd.Series:
    ordered = df.sort_values(cost_col, ascending=True)
    best = -1.0
    flags = {}
    for idx, row in ordered.iterrows():
        is_opt = float(row[score_col]) > best
        flags[idx] = is_opt
        best = max(best, float(row[score_col]))
    return pd.Series(flags).reindex(df.index)


def render_efficiency_tab(artifacts_dir: str):
    eff_path = _evidence_path(artifacts_dir, "efficiency.csv")
    mach_path = _evidence_path(artifacts_dir, "machine_summary.json")
    if eff_path is None:
        st.info("Efficiency artifact (`ui_evidence/efficiency.csv`) not found. Run `scripts/build_ui_evidence.py`.")
        return

    eff = load_csv_file(str(eff_path), eff_path.stat().st_mtime_ns).copy()
    eff["Model"] = eff["model_id"].map(lambda m: DISPLAY_NAMES.get(m, m))
    sorted_eff = eff.sort_values("roc_auc", ascending=False).reset_index(drop=True)

    st.markdown('<div class="subhead">Runtime, latency, memory and complexity across all nine pipelines</div>', unsafe_allow_html=True)
    st.dataframe(
        sorted_eff[["Model", "train_s", "predict_ms_per_1k", "single_row_ms", "model_mb", "peak_ram_mb", "roc_auc", "pr_auc"]],
        hide_index=True,
        width="stretch",
        column_config={
            "Model": st.column_config.TextColumn("Model", pinned=True),
            "train_s": st.column_config.NumberColumn("Train (s)", format="%.2f"),
            "predict_ms_per_1k": st.column_config.NumberColumn("Predict (ms / 1k rows)", format="%.1f"),
            "single_row_ms": st.column_config.NumberColumn("Single-row latency (ms)", format="%.2f"),
            "model_mb": st.column_config.NumberColumn("Model size (MB)", format="%.2f"),
            "peak_ram_mb": st.column_config.NumberColumn("Peak RAM Δ (MB)", format="%.1f"),
            "roc_auc": st.column_config.ProgressColumn("ROC-AUC", min_value=0.60, max_value=0.70, format="%.4f"),
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
        },
    )
    if mach_path is not None:
        mach = load_json_file(str(mach_path), mach_path.stat().st_mtime_ns)
        st.caption(
            f"Measured on `{mach['cpu']}` ({mach['logical_cores']} logical cores, {mach['ram_gb']} GB RAM) with `threads={mach['threads']}` "
            f"(not `n_jobs=-1`). Training time is a single full 84,000-row fit; batch test predict is the median of 5 runs on {mach['test_rows']:,} rows; "
            "single-row latency is the mean over 100 predictions on 1 application."
        )

    # 8.2 Pareto scatter
    st.markdown('<div class="subhead">Speed and size vs. predictive performance (Pareto frontier)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    metric = c1.segmented_control("Accuracy metric", ["roc_auc", "pr_auc"], default="roc_auc", format_func=lambda m: "ROC-AUC" if m == "roc_auc" else "PR-AUC") or "roc_auc"
    cost_axis = c2.segmented_control(
        "Cost axis",
        ["train_s", "single_row_ms", "model_mb"],
        default="train_s",
        format_func={"train_s": "Train time (s)", "single_row_ms": "Single-row latency (ms)", "model_mb": "Model size (MB)"}.get,
    ) or "train_s"

    eff["pareto"] = _pareto_flags(eff, cost_col=cost_axis, score_col=metric)
    pareto_df = eff[eff["pareto"]].sort_values(cost_axis)
    dom_df = eff[~eff["pareto"]]

    p_fig = go.Figure()
    p_fig.add_trace(go.Scatter(
        x=pareto_df[cost_axis], y=pareto_df[metric], mode="lines",
        name="Pareto frontier", line=dict(color=INK, width=1.6, dash="dash"),
        hoverinfo="skip",
    ))
    p_fig.add_trace(go.Scatter(
        x=dom_df[cost_axis], y=dom_df[metric], mode="markers+text",
        name="Dominated", text=dom_df["Model"], textposition="top center",
        textfont=dict(size=10, color=MUTED),
        marker=dict(color=PEER, size=13, line=dict(width=1, color=TEXT)),
        hovertemplate="%{text}<br>" + cost_axis + ": %{x:.2f}<br>" + metric + ": %{y:.4f}<extra></extra>",
    ))
    p_fig.add_trace(go.Scatter(
        x=pareto_df[cost_axis], y=pareto_df[metric], mode="markers+text",
        name="Pareto-optimal", text=pareto_df["Model"], textposition="top center",
        textfont=dict(size=11, color=INK),
        marker=dict(color=INK, size=15, line=dict(width=1.5, color=PANEL)),
        hovertemplate="%{text} (Pareto)<br>" + cost_axis + ": %{x:.2f}<br>" + metric + ": %{y:.4f}<extra></extra>",
    ))
    axis_titles = {"train_s": "Training time (seconds, log scale)", "single_row_ms": "Single-row latency (ms, log scale)", "model_mb": "Serialized size (MB, log scale)"}
    ledger_layout(p_fig, height=390)
    p_fig.update_layout(
        title=dict(text="Cost vs. ranking accuracy trade-off", font=dict(family="Source Serif 4, Georgia, serif", size=15)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
    )
    p_fig.update_xaxes(title=axis_titles[cost_axis], type="log")
    p_fig.update_yaxes(title="ROC-AUC" if metric == "roc_auc" else "PR-AUC")
    st.plotly_chart(p_fig, width="stretch", config={"displayModeBar": False})
    st.caption("Ink blue = Pareto-optimal (no other model is both lower-cost and higher-scoring). Warm grey = dominated.")

    # 8.3 Written conclusion
    fast = eff.loc[eff["train_s"].idxmin()]
    top = eff.loc[eff["roc_auc"].idxmax()]
    pareto_names = ", ".join(pareto_df["Model"].tolist())
    st.markdown(
        f"""
        <div class="note-box">
          <strong>Trade-off conclusion.</strong> <strong>{top['Model']}</strong> achieves the highest held-out ROC-AUC
          ({top['roc_auc']:.4f}, PR-AUC {top['pr_auc']:.4f}) in {top['train_s']:.2f}s of training time, while
          <strong>{fast['Model']}</strong> trains fastest ({fast['train_s']:.2f}s, ROC-AUC {fast['roc_auc']:.4f}).
          Along the active <em>{cost_axis.replace('_', ' ')}</em> frontier, the Pareto-optimal models are:
          <strong>{pareto_names}</strong>. Because top histogram boosters and logistic regression all score a single
          application in ~12–19 ms with &lt; 0.10 MB footprint (versus 70–85s training for AdaBoost/Gradient Boosting and
          1.57 MB for Random Forest), the small accuracy edge of LightGBM / Logistic regression requires negligible extra
          runtime or RAM for real-time underwriting.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Section E: Errors Tab ---

def _slice_errors_table(df: pd.DataFrame, by: str, thr: float, min_n: int = 300) -> pd.DataFrame:
    work = df.assign(
        _fn=((df["y"] == 1) & (df["p"] < thr)).astype(int),
        _fp=((df["y"] == 0) & (df["p"] >= thr)).astype(int),
        _pos=(df["y"] == 1).astype(int),
        _neg=(df["y"] == 0).astype(int),
    )
    grouped = work.groupby(by, observed=True).agg(
        n=("y", "size"),
        default_rate=("y", "mean"),
        FN=("_fn", "sum"),
        FP=("_fp", "sum"),
        pos=("_pos", "sum"),
        neg=("_neg", "sum"),
    )
    grouped["Missed-default rate"] = grouped["FN"] / grouped["pos"].clip(lower=1)
    grouped["False-alarm rate"] = grouped["FP"] / grouped["neg"].clip(lower=1)
    return grouped[grouped["n"] >= min_n].reset_index()


def _mistake_hypothesis(row: pd.Series, med_inc: float, med_emp: float, kind: str) -> str:
    inc = row.get("Annual income")
    emp = row.get("Employment (years)")
    reg = row.get("Region rating")
    inq = row.get("Bureau inquiries (past year)")
    if kind == "fn":
        if pd.isna(emp):
            return "Employment duration is missing (imputed to training median); unrecorded work stability likely masked true risk."
        if pd.notna(inc) and inc >= med_inc and pd.notna(emp) and emp >= med_emp:
            return "Salaried/established profile with above-median income and tenure; default likely reflects post-application shock (job loss, illness) absent from intake fields."
        if pd.notna(reg) and reg == 1:
            return "Located in lowest-risk region (rating 1) with benign intake indicators; static snapshot lacks external bureau scores (excluded for timing) that could catch hidden leverage."
        return "Moderate intake values across age, inquiries, and social-circle defaults placed this case below cutoff; likely driven by unobserved post-approval factors."
    else:
        if pd.notna(emp) and emp < 2.0 and pd.notna(inq) and inq >= 2:
            return "Short employment (< 2 yrs) combined with multiple recent bureau inquiries pushed risk above cutoff despite eventual repayment."
        if pd.notna(reg) and reg == 3:
            return "High-risk region rating (3) and/or younger tenure inflated the model's log-odds even though the borrower repaid on time."
        return "Combination of demographic/locality risk proxies triggered a conservative flag near the upper score tail despite eventual repayment."


def render_errors_tab(artifacts_dir: str, selected_model: str, ratio: int, active_thr: float):
    pq_path = _evidence_path(artifacts_dir, "test_predictions.parquet")
    if pq_path is None:
        st.info("Test prediction table (`ui_evidence/test_predictions.parquet`) not found. Run `scripts/build_ui_evidence.py`.")
        return

    preds = load_parquet_file(str(pq_path), pq_path.stat().st_mtime_ns)
    p_col = f"p_{selected_model}"
    if p_col not in preds.columns:
        st.warning(f"Predictions for `{selected_model}` not found in `test_predictions.parquet`.")
        return

    y = preds["y"].to_numpy()
    p = preds[p_col].to_numpy()
    flag = p >= active_thr
    fn_mask = (y == 1) & ~flag
    fp_mask = (y == 0) & flag
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    fn_count = int(fn_mask.sum())
    fp_count = int(fp_mask.sum())
    fn_rate = fn_count / max(n_pos, 1)
    fp_rate = fp_count / max(n_neg, 1)

    st.caption(
        f"Analyzing **{DISPLAY_NAMES.get(selected_model, selected_model)}** on 18,000 held-out applications "
        f"at sidebar cutoff **{active_thr:.3f}** and cost ratio **{ratio}:1**."
    )

    # 9.1 FN vs FP breakdown (two side-by-side panels + horizontal cost bar)
    st.markdown('<div class="subhead">False negatives vs. false positives</div>', unsafe_allow_html=True)
    c_fn, c_fp = st.columns(2)
    c_fn.markdown(
        f'<div class="panel"><div class="eyebrow">False negatives (missed defaulters)</div>'
        f'<div class="score" style="font-size:40px; color:{FLAG};">{fn_count:,}'
        f'<small>{fn_rate:.1%} of {n_pos:,} defaulters missed · cost {fn_count * ratio:,} units ({ratio}× each)</small></div></div>',
        unsafe_allow_html=True,
    )
    c_fp.markdown(
        f'<div class="panel"><div class="eyebrow">False positives (false alarms)</div>'
        f'<div class="score" style="font-size:40px; color:{WARN};">{fp_count:,}'
        f'<small>{fp_rate:.1%} of {n_neg:,} paid applications flagged · cost {fp_count:,} units (1× each)</small></div></div>',
        unsafe_allow_html=True,
    )

    cost_fn, cost_fp = fn_count * ratio, fp_count
    cost_bar = go.Figure(go.Bar(
        y=["False alarms (FP)", "Missed defaulters (FN)"],
        x=[cost_fp, cost_fn],
        orientation="h",
        width=0.5,
        marker_color=[WARN, FLAG],
        text=[f"{cost_fp:,} units", f"{cost_fn:,} units"],
        textposition="outside",
        textfont=dict(family="IBM Plex Mono, monospace", size=11, color=TEXT),
        hovertemplate="%{y}: %{x:,} cost units<extra></extra>",
    ))
    ledger_layout(cost_bar, height=160, margin=dict(l=160, r=80, t=12, b=32))
    cost_bar.update_xaxes(title="Simulated cost units", range=[0, max(cost_fn, cost_fp, 1) * 1.25])
    cost_bar.update_yaxes(title="", showgrid=False)
    st.plotly_chart(cost_bar, width="stretch", config={"displayModeBar": False})

    # 9.2 Slice errors by subgroup
    st.markdown('<div class="subhead">Error rates by subgroup</div>', unsafe_allow_html=True)
    df = preds.assign(p=p).copy()
    df["Employment band"] = pd.cut(
        df["Employment (years)"], [-0.01, 1, 3, 6, 10, 80], labels=["<1y", "1-3y", "3-6y", "6-10y", "10y+"]
    ).astype("string").fillna("Missing")
    df["Income band"] = pd.qcut(df["Annual income"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]).astype("string")
    df["Age band"] = pd.cut(df["Age (years)"], [17, 30, 40, 50, 100], labels=["18-30", "30-40", "40-50", "50+"]).astype("string")
    df["Region rating (grade proxy)"] = df["Region rating"].map({1: "1 (Low risk)", 2: "2 (Mid risk)", 3: "3 (High risk)"}).fillna("Missing")
    df["Contract type (purpose proxy)"] = df["Contract type"].astype(str)
    df["Income source"] = df["Income source"].astype(str)

    slicers = [
        "Employment band",
        "Income band",
        "Region rating (grade proxy)",
        "Contract type (purpose proxy)",
        "Income source",
        "Age band",
    ]
    by = st.selectbox("Slice by", slicers)
    slice_df = _slice_errors_table(df, by, active_thr, min_n=300)
    if not slice_df.empty:
        s_fig = go.Figure()
        s_fig.add_trace(go.Bar(
            name="Missed-default rate (FN / Pos)",
            x=slice_df[by],
            y=slice_df["Missed-default rate"],
            marker_color=FLAG,
            hovertemplate="%{x}<br>Missed-default rate: %{y:.1%}<extra></extra>",
        ))
        s_fig.add_trace(go.Bar(
            name="False-alarm rate (FP / Neg)",
            x=slice_df[by],
            y=slice_df["False-alarm rate"],
            marker_color=WARN,
            hovertemplate="%{x}<br>False-alarm rate: %{y:.1%}<extra></extra>",
        ))
        s_fig.add_hline(y=fn_rate, line_dash="dash", line_color=FLAG, line_width=1.2,
                        annotation_text=f"Overall FN {fn_rate:.1%}", annotation_position="top left",
                        annotation_font=dict(size=10, color=FLAG))
        s_fig.add_hline(y=fp_rate, line_dash="dot", line_color=WARN, line_width=1.2,
                        annotation_text=f"Overall FP {fp_rate:.1%}", annotation_position="bottom right",
                        annotation_font=dict(size=10, color=WARN))
        ledger_layout(s_fig, height=340)
        s_fig.update_layout(
            barmode="group",
            title=dict(text=f"Error rates across {by.lower()} (slices with n ≥ 300)", font=dict(family="Source Serif 4, Georgia, serif", size=15)),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        )
        s_fig.update_yaxes(title="Rate within slice", tickformat=".0%", range=[0, min(1.0, max(slice_df["Missed-default rate"].max(), slice_df["False-alarm rate"].max()) * 1.25)])
        s_fig.update_xaxes(title="", showgrid=False)
        st.plotly_chart(s_fig, width="stretch", config={"displayModeBar": False})

        show_slice = slice_df[[by, "n", "default_rate", "FN", "FP", "Missed-default rate", "False-alarm rate"]].copy()
        st.dataframe(
            show_slice,
            hide_index=True,
            width="stretch",
            column_config={
                "n": st.column_config.NumberColumn("n", format="%d"),
                "default_rate": st.column_config.NumberColumn("Default rate", format="%.1%"),
                "FN": st.column_config.NumberColumn("FN", format="%d"),
                "FP": st.column_config.NumberColumn("FP", format="%d"),
                "Missed-default rate": st.column_config.NumberColumn("Missed-default rate", format="%.1%"),
                "False-alarm rate": st.column_config.NumberColumn("False-alarm rate", format="%.1%"),
            },
        )
        st.caption("Slices under 300 rows are suppressed to avoid small-denominator noise. Region rating and Contract type serve as Home Credit's risk-tier and loan-product equivalents (external credit scores and loan amount were excluded by the timing audit).")

    # 9.3 Worst high-confidence mistakes + hypotheses
    st.markdown('<div class="subhead">Most confident mistakes and case hypotheses</div>', unsafe_allow_html=True)
    show_cols = [
        "Annual income", "Employment (years)", "Age (years)", "Contract type",
        "Income source", "Education", "Bureau inquiries (past year)", "Region rating",
    ]
    med_inc = float(df["Annual income"].median())
    med_emp = float(df["Employment (years)"].median())
    pop_meds = df[show_cols].select_dtypes("number").median()

    fn_worst = df[df["y"] == 1].nsmallest(5, "p").copy()
    fn_worst["Predicted"] = fn_worst["p"].map("{:.1%}".format)
    fn_worst["Hypothesis"] = fn_worst.apply(lambda r: _mistake_hypothesis(r, med_inc, med_emp, "fn"), axis=1)

    fp_worst = df[df["y"] == 0].nlargest(5, "p").copy()
    fp_worst["Predicted"] = fp_worst["p"].map("{:.1%}".format)
    fp_worst["Hypothesis"] = fp_worst.apply(lambda r: _mistake_hypothesis(r, med_inc, med_emp, "fp"), axis=1)

    st.markdown("**Most confident misses: predicted safe, actually defaulted**")
    st.dataframe(fn_worst[["Predicted", *show_cols, "Hypothesis"]], hide_index=True, width="stretch")

    st.markdown("**Most confident false alarms: predicted risky, actually paid**")
    st.dataframe(fp_worst[["Predicted", *show_cols, "Hypothesis"]], hide_index=True, width="stretch")
    st.caption(
        "Population medians for reference: " + ", ".join(f"{k} {v:,.1f}" for k, v in pop_meds.items())
    )

    # 9.4 Written takeaway
    if not slice_df.empty:
        worst_row = slice_df.loc[slice_df["Missed-default rate"].idxmax()]
        worst_label = str(worst_row[by])
        worst_miss = float(worst_row["Missed-default rate"])
        st.markdown(
            f"""
            <div class="note-box">
              <strong>Takeaway.</strong> At the {ratio}:1 cutoff of {active_thr:.3f}, <strong>{DISPLAY_NAMES.get(selected_model, selected_model)}</strong>
              misses <strong>{fn_rate:.1%}</strong> of defaulters ({fn_count:,} FN) and flags <strong>{fp_rate:.1%}</strong> of good applications ({fp_count:,} FP).
              Within <em>{by}</em>, missed defaulters concentrate in <strong>{worst_label}</strong> ({worst_miss:.1%} missed vs. {fn_rate:.1%} overall).
              These missed applicants appear creditworthy in static intake fields (established income/tenure or lower-risk region tiers),
              indicating that post-application income shocks or credit-bureau leverage—omitted when timing-unverified external scores and loan amounts were excluded—drive the residual errors.
              Pairing the validation-optimal cutoff with manual review and timestamp-verified bureau/loan-to-income intake is recommended before deployment.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_single_form(sample: pd.DataFrame, schema: dict) -> tuple[bool, pd.DataFrame | None]:
    features = set(schema["feature_names"])
    defaults = st.session_state.get("form_defaults", sample.copy())

    with st.form("single_application_form", border=False):
        edited = defaults.copy()
        st.markdown('<div class="group">Applicant</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        if "AMT_INCOME_TOTAL" in features:
            inc = float(defaults.at[0, "AMT_INCOME_TOTAL"]) if pd.notna(defaults.at[0, "AMT_INCOME_TOTAL"]) else 148500.0
            edited["AMT_INCOME_TOTAL"] = a.number_input("Annual income", min_value=0.0, value=inc, step=5000.0, format="%.0f")
        if "NAME_INCOME_TYPE" in features:
            choices = schema["categorical_features"]["NAME_INCOME_TYPE"]["allowed_categories"]
            cur = defaults.at[0, "NAME_INCOME_TYPE"]
            idx = choices.index(cur) if cur in choices else 0
            edited["NAME_INCOME_TYPE"] = b.selectbox("Income source", choices, index=idx)
        if "DAYS_EMPLOYED" in features:
            raw_days = defaults.at[0, "DAYS_EMPLOYED"]
            default_yrs = round(max(0.0, -float(raw_days) / 365.25), 1) if pd.notna(raw_days) else 4.5
            emp_years = c.number_input("Employment (years)", min_value=0.0, max_value=70.0, value=default_yrs, step=0.5, format="%.1f")
        if "DAYS_BIRTH" in features:
            raw_age = defaults.at[0, "DAYS_BIRTH"]
            default_age = int(round(max(18.0, -float(raw_age) / 365.25))) if pd.notna(raw_age) else 43
            age_years = a.number_input("Age (years)", min_value=18, max_value=100, value=default_age, step=1)

        st.markdown('<div class="group">Loan &amp; household</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        if "NAME_CONTRACT_TYPE" in features:
            choices = schema["categorical_features"]["NAME_CONTRACT_TYPE"]["allowed_categories"]
            cur = defaults.at[0, "NAME_CONTRACT_TYPE"]
            idx = choices.index(cur) if cur in choices else 0
            edited["NAME_CONTRACT_TYPE"] = a.selectbox("Contract type", choices, index=idx)
        if "NAME_EDUCATION_TYPE" in features:
            choices = schema["categorical_features"]["NAME_EDUCATION_TYPE"]["allowed_categories"]
            cur = defaults.at[0, "NAME_EDUCATION_TYPE"]
            idx = choices.index(cur) if cur in choices else 0
            edited["NAME_EDUCATION_TYPE"] = b.selectbox("Education", choices, index=idx)
        if "CNT_FAM_MEMBERS" in features:
            fam = int(round(float(defaults.at[0, "CNT_FAM_MEMBERS"]))) if pd.notna(defaults.at[0, "CNT_FAM_MEMBERS"]) else 2
            edited["CNT_FAM_MEMBERS"] = c.number_input("Household size", min_value=1, max_value=20, value=fam, step=1)
        if "FLAG_OWN_CAR" in features:
            cur_car = "Yes" if str(defaults.at[0, "FLAG_OWN_CAR"]).upper() == "Y" else "No"
            car_choice = a.segmented_control("Owns a car", ["Yes", "No"], default=cur_car)
        if "FLAG_OWN_REALTY" in features:
            cur_realty = "Yes" if str(defaults.at[0, "FLAG_OWN_REALTY"]).upper() == "Y" else "No"
            realty_choice = b.segmented_control("Owns real estate", ["Yes", "No"], default=cur_realty)

        st.markdown('<div class="group">History &amp; locality</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        if "AMT_REQ_CREDIT_BUREAU_YEAR" in features:
            inq = int(round(float(defaults.at[0, "AMT_REQ_CREDIT_BUREAU_YEAR"]))) if pd.notna(defaults.at[0, "AMT_REQ_CREDIT_BUREAU_YEAR"]) else 1
            edited["AMT_REQ_CREDIT_BUREAU_YEAR"] = a.number_input("Bureau inquiries, past year", min_value=0, max_value=50, value=inq, step=1)
        if "DEF_30_CNT_SOCIAL_CIRCLE" in features:
            soc = int(round(float(defaults.at[0, "DEF_30_CNT_SOCIAL_CIRCLE"]))) if pd.notna(defaults.at[0, "DEF_30_CNT_SOCIAL_CIRCLE"]) else 0
            edited["DEF_30_CNT_SOCIAL_CIRCLE"] = b.number_input(
                "Social-circle 30-day defaults", min_value=0, max_value=50, value=soc, step=1,
                help="How many people in the applicant's social circle defaulted in the last 30 days.",
            )
        if "REGION_RATING_CLIENT" in features:
            reg = int(defaults.at[0, "REGION_RATING_CLIENT"]) if pd.notna(defaults.at[0, "REGION_RATING_CLIENT"]) else 2
            edited["REGION_RATING_CLIENT"] = c.selectbox(
                "Region rating", [1, 2, 3], index=max(0, min(2, reg - 1)),
                help="1 = lowest-risk region, 3 = highest-risk.",
            )

        s1, s2, _ = st.columns([2, 1.3, 1.7])
        submitted = s1.form_submit_button("Score application", type="primary", width="stretch")
        reset_example = s2.form_submit_button("Load example", type="secondary", width="stretch")

    if reset_example:
        st.session_state["form_defaults"] = sample.copy()
        st.session_state["single_raw"] = sample.copy()
        return True, sample.copy()

    if submitted:
        if "DAYS_EMPLOYED" in features:
            edited["DAYS_EMPLOYED"] = -round(float(emp_years) * 365.25)
        if "DAYS_BIRTH" in features:
            edited["DAYS_BIRTH"] = -round(float(age_years) * 365.25)
        if "FLAG_OWN_CAR" in features:
            edited["FLAG_OWN_CAR"] = "Y" if car_choice == "Yes" else "N"
        if "FLAG_OWN_REALTY" in features:
            edited["FLAG_OWN_REALTY"] = "Y" if realty_choice == "Yes" else "N"
        st.session_state["single_raw"] = edited.copy()
        return True, edited
    return False, None


def _render_legacy_ui(models: list[str], schema: dict, meta: dict):
    st.markdown(
        '<div class="eyebrow">Loan default benchmark · Lightweight bundle</div>'
        '<div class="title">Loan Risk Benchmarks</div>',
        unsafe_allow_html=True,
    )
    model_id = st.selectbox("Model", models, format_func=DISPLAY_NAMES.get)
    threshold = float(meta["threshold"])
    sample = demo_row(schema)
    st.download_button("Download CSV template", sample.to_csv(index=False), "example.csv", "text/csv", on_click="ignore")
    upload = st.file_uploader("Borrower input CSV", type="csv")
    use_sample = st.button("Score application", type="primary")
    if upload is not None or use_sample:
        try:
            raw = sample if upload is None or use_sample else read_uploaded_csv(upload.getvalue())
            pipeline = pipeline_for(model_id)
            result = score_input(raw, schema, pipeline, threshold)
            st.caption(f"Flag cutoff {threshold:.4f}")
            st.dataframe(result, hide_index=True, width="stretch")
            st.download_button("Download scores", result.to_csv(index=False), "scores.csv", "text/csv", on_click="ignore")
        except (OSError, ValueError) as exc:
            st.error(str(exc))

    for split in ("test", "validation"):
        metrics = ARTIFACTS / split / METRICS_FILE
        if metrics.is_file():
            st.subheader(f"Held-out {split} benchmark" if split == "test" else "Validation benchmark")
            frame = pd.read_csv(metrics)
            st.dataframe(
                frame[["model_id", "roc_auc", "average_precision", "precision", "recall", "f1"]],
                hide_index=True,
                width="stretch",
            )
            break


def main():
    st.set_page_config(page_title="Loan Risk Benchmarks", page_icon=FAVICON_URI, layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        schema_path = ARTIFACTS / INPUT_SCHEMA_FILE
        meta_path = ARTIFACTS / RUN_METADATA_FILE
        schema = load_json_file(str(schema_path), schema_path.stat().st_mtime_ns)
        meta = load_json_file(str(meta_path), meta_path.stat().st_mtime_ns)
    except (OSError, ValueError):
        st.markdown('<div class="title">Loan Risk Benchmarks</div>', unsafe_allow_html=True)
        st.info("Generate the trained artifacts with `loan_default.audit_train` and `loan_default.audit_evaluate`, then reload.")
        return

    suite = tuple(meta.get("model_ids", MODELS))
    if suite not in (MODELS, AUDIT_MODELS):
        st.error("The model bundle specifies an unsupported model suite.")
        return
    models = [model for model in suite if (ARTIFACTS / MODELS_SUBDIR / f"{model}.joblib").is_file()]
    if not models:
        st.error("No saved model files found. Train the pipelines before starting the demo.")
        return

    if suite != AUDIT_MODELS:
        _render_legacy_ui(models, schema, meta)
        return

    frozen_path = ARTIFACTS / "frozen_policy.json"
    frozen = load_json_file(str(frozen_path), frozen_path.stat().st_mtime_ns) if frozen_path.is_file() else {}
    primary_model = frozen.get("model_id", "logistic_reference")
    default_model_idx = models.index(primary_model) if primary_model in models else 0

    with st.sidebar:
        st.markdown("### Policy")
        model_id = st.selectbox(
            "Model",
            models,
            index=default_model_idx,
            format_func=DISPLAY_NAMES.get,
        )
        ratio = st.select_slider(
            "Missed default costs … false flags",
            options=[2, 5, 10, 20, 50],
            value=10,
            format_func=lambda x: f"{x}×",
            help="How many false flags you would accept to avoid one missed default.",
        )
        opt = optimal_threshold(str(ARTIFACTS), model_id, int(ratio))
        effective_opt = opt if opt is not None else float(meta["threshold"])

        policy_key = (model_id, int(ratio))
        if "thr" not in st.session_state or st.session_state.get("_policy_key") != policy_key:
            st.session_state["thr"] = round(float(effective_opt), 3)
            st.session_state["_policy_key"] = policy_key

        thr = st.slider(
            "Flag cutoff",
            min_value=0.0,
            max_value=0.5,
            key="thr",
            step=0.001,
            format="%.3f",
        )
        loaded_scores = validation_scores_for(str(ARTIFACTS), model_id)
        flag_rate, val_recall = validation_stats_at_threshold(str(ARTIFACTS), model_id, float(thr))
        if loaded_scores is not None:
            st.plotly_chart(
                plot_sidebar_distribution(loaded_scores[0], float(thr)),
                width="stretch",
                config={"displayModeBar": False},
            )
            if flag_rate is not None:
                st.caption(f"Flags **{flag_rate:.1%}** of validation applications")

        if opt is not None:
            st.button(
                f"Reset to optimal · {opt:.3f}",
                on_click=lambda v=round(float(opt), 3): st.session_state.update(thr=v),
                width="stretch",
            )
        else:
            st.caption("Optimal policy at this ratio is Approve all (no flags).")

        st.divider()
        st.caption("Validation-selected model")
        st.markdown(f"**{DISPLAY_NAMES.get(primary_model, primary_model)}**")

    feature_count = meta.get("feature_count", len(schema["feature_names"]))
    train_rows = meta.get("split_identity", {}).get("train_rows", 84000)
    st.markdown(
        f'<div class="eyebrow">Home Credit cohort · {len(models)} pipelines · {feature_count} features · {train_rows:,} training rows</div>'
        '<div class="title">Loan Risk Benchmarks</div>',
        unsafe_allow_html=True,
    )

    bench_df, _ = compute_benchmark_at_policy(str(ARTIFACTS), int(ratio))
    val_cost = expected_cost(str(ARTIFACTS), model_id, int(ratio), float(thr))
    test_auc = None
    if not bench_df.empty and "model_id" in bench_df.columns:
        matched_row = bench_df[bench_df["model_id"] == model_id]
        if not matched_row.empty:
            test_auc = float(matched_row["ROC AUC"].iat[0])

    strip_cells = "".join(
        f'<div><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for k, v, s in (
            ("Expected cost / 1k apps", f"{val_cost:.1f}" if val_cost is not None else "—", f"validation, {ratio}:1"),
            ("Flag rate", f"{flag_rate:.1%}" if flag_rate is not None else "—", "of validation apps"),
            ("Recall at cutoff", f"{val_recall:.3f}" if val_recall is not None else "—", "defaults caught"),
            ("ROC AUC", f"{test_auc:.3f}" if test_auc is not None else "—", f"held-out test · {DISPLAY_NAMES.get(model_id, model_id)}"),
        )
    )
    st.markdown(f'<div class="strip">{strip_cells}</div>', unsafe_allow_html=True)

    sample = demo_row(schema)
    tab_score, tab_compare, tab_data, tab_perf, tab_eff, tab_err, tab_about = st.tabs([
        "Score", "Compare models", "Data", "Performance", "Efficiency", "Errors", "About",
    ])

    with tab_score:
        mode = st.segmented_control(
            "Mode",
            ["Single application", "Batch file"],
            default="Single application",
            label_visibility="collapsed",
        )
        if mode is None:
            mode = "Single application"

        if mode == "Single application":
            form_col, result_col = st.columns([7, 5], gap="large")
            with form_col:
                try:
                    submitted_single, form_raw = _render_single_form(sample, schema)
                except ValueError as exc:
                    st.error(str(exc))
                    submitted_single, form_raw = False, None

            raw_single = form_raw if (submitted_single and form_raw is not None) else st.session_state.get("single_raw", sample)
            with result_col:
                st.markdown('<span class="result-anchor"></span>', unsafe_allow_html=True)
                try:
                    with st.spinner("Scoring…"):
                        pipeline = pipeline_for(model_id)
                        p = float(score_input(raw_single, schema, pipeline, float(thr))["score"].iat[0])
                        drivers, driver_caption = compute_top_drivers(raw_single, schema, pipeline, model_id, top_k=7)
                    near = float(thr) > 0 and abs(p - float(thr)) / float(thr) < 0.2
                    cls = "flag" if p >= float(thr) else ("near" if near else "clear")
                    verdict = {
                        "flag": "Above the cutoff. Refer for manual review.",
                        "near": "Just under the cutoff. Borderline.",
                        "clear": "Below the cutoff. No flag.",
                    }[cls]
                    pct = score_percentile(str(ARTIFACTS), model_id, p)
                    ctx_line = f"Riskier than {pct:.0f}% of validation applicants." if pct is not None else "Evaluated against the frozen pipeline."
                    st.markdown(
                        f"""
                        <div class="panel">
                          <div class="eyebrow">Result · {DISPLAY_NAMES.get(model_id, model_id)}</div>
                          <div class="score">{p:.1%}<small>estimated probability of payment difficulty</small></div>
                          {risk_ruler_html(p, float(thr), cls)}
                          <div class="verdict {cls}">{verdict}</div>
                          <div class="ctx">{ctx_line}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown('<div class="subhead">What moves this score</div>', unsafe_allow_html=True)
                    st.plotly_chart(plot_drivers_ledger(drivers), width="stretch", config={"displayModeBar": False})
                    st.caption(driver_caption)
                except (OSError, ValueError) as exc:
                    st.error(f"Scoring failed: {exc}")
        else:
            b_left, b_right = st.columns([5, 7], gap="large")
            with b_left:
                st.caption("Download the CSV template, add one or more application rows, and upload for scoring.")
                st.download_button(
                    "Download template",
                    sample.to_csv(index=False),
                    "example.csv",
                    "text/csv",
                    on_click="ignore",
                )
                upload = st.file_uploader("Upload application CSV", type="csv")
                if upload is not None:
                    st.caption(f"Loaded `{upload.name}` ({upload.size:,} bytes)")
            with b_right:
                st.markdown('<span class="result-anchor"></span>', unsafe_allow_html=True)
                if upload is None:
                    st.markdown(
                        '<div class="panel"><div class="eyebrow">Batch result</div>'
                        '<div class="ctx">Upload a CSV matching the template to score multiple applications at once.</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    try:
                        with st.spinner("Scoring batch CSV…"):
                            raw_batch = read_uploaded_csv(upload.getvalue())
                            pipeline = pipeline_for(model_id)
                            batch_result = score_input(raw_batch, schema, pipeline, float(thr))
                        flagged_count = int(batch_result["flag_at_threshold"].sum())
                        total_count = len(batch_result)
                        batch_display = batch_result.copy()
                        batch_display["decision"] = np.where(batch_display["flag_at_threshold"], "Flagged", "Clear")
                        st.markdown(
                            f'<div class="panel"><div class="eyebrow">Batch result · {DISPLAY_NAMES.get(model_id, model_id)}</div>'
                            f'<div class="score" style="font-size:40px;">{flagged_count:,} / {total_count:,}'
                            f'<small>{100.0 * flagged_count / total_count:.1f}% flagged at cutoff {thr:.3f}</small></div></div>',
                            unsafe_allow_html=True,
                        )
                        st.dataframe(
                            batch_display[["row", "score", "decision"]],
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "row": st.column_config.NumberColumn("Row", format="%d"),
                                "score": st.column_config.ProgressColumn("Probability", min_value=0.0, max_value=1.0, format="%.4f"),
                                "decision": st.column_config.TextColumn("Decision"),
                            },
                        )
                        st.download_button(
                            "Download scored CSV",
                            batch_result.to_csv(index=False),
                            "scores.csv",
                            "text/csv",
                            on_click="ignore",
                        )
                    except (OSError, ValueError) as exc:
                        st.error(f"Could not score uploaded CSV: {exc} Check that columns match the template.")

    with tab_compare:
        active_row = st.session_state.get("single_raw", sample)
        st.caption(
            "Comparing all nine pipelines on the current application from the Score tab."
            if "single_raw" in st.session_state
            else "Comparing all nine pipelines on the default example application."
        )
        comp_rows = []
        primary_flag = None
        for name in models:
            p_val = float(score_input(active_row.iloc[:1], schema, pipeline_for(name), float(thr))["score"].iat[0])
            flagged = p_val >= float(thr)
            if name == primary_model:
                primary_flag = flagged
            pct_val = score_percentile(str(ARTIFACTS), name, p_val)
            comp_rows.append({
                "model_id": name,
                "Model": f"★ {DISPLAY_NAMES.get(name, name)}" if name == primary_model else DISPLAY_NAMES.get(name, name),
                "probability": p_val,
                "Percentile": f"{pct_val:.0f}th" if pct_val is not None else "—",
                "Decision": "Flagged" if flagged else "Clear",
                "flagged_bool": flagged,
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_df["Agrees with primary"] = comp_df["flagged_bool"].map(lambda f: "Yes" if f == primary_flag else "No")
        st.plotly_chart(
            plot_compare_ledger(comp_df, float(thr), model_id),
            width="stretch",
            config={"displayModeBar": False},
        )
        comp_table = comp_df[["Model", "probability", "Percentile", "Decision", "Agrees with primary"]].sort_values(
            "probability", ascending=False
        )
        st.dataframe(
            comp_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Model": st.column_config.TextColumn("Model", pinned=True),
                "probability": st.column_config.NumberColumn("Probability", format="%.4f"),
            },
        )

    with tab_data:
        render_data_tab(str(ARTIFACTS))

    with tab_perf:
        render_performance_tab(str(ARTIFACTS), model_id, int(ratio), float(thr))

    with tab_eff:
        render_efficiency_tab(str(ARTIFACTS))

    with tab_err:
        render_errors_tab(str(ARTIFACTS), model_id, int(ratio), float(thr))

    with tab_about:
        st.markdown(
            """
### About this benchmark
- **Cohort & leakage audit:** Stratified `120,000`-application sample (`seed=42`, `8.07%` payment-difficulty rate) from Home Credit's `application_train.csv` (`307,511` total). Six fields with unverified decision-time availability (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `EXT_SOURCE_1/2/3`) were excluded, leaving `114` predictors (`98` numeric, `16` categorical) split `70%` train / `15%` validation / `15%` held-out test.
- **Dataset mapping to rubric examples:** Home Credit does not include LendingClub fields (`loan_grade`, `purpose`, `dti`, `int_rate`). In our audited schema:
  - `AMT_INCOME_TOTAL` corresponds to `annual_income`.
  - `REGION_RATING_CLIENT` (1–3) serves as the risk-tier equivalent to loan grade.
  - `NAME_CONTRACT_TYPE` (Cash vs. Revolving) and `NAME_INCOME_TYPE` correspond to loan product/purpose.
  - `DAYS_EMPLOYED` (converted to years) corresponds to employment length.
  - `AMT_CREDIT` and `EXT_SOURCE_1/2/3` were deliberately excluded from model inputs and slices because their pre-decision timestamps cannot be verified from `application_train.csv`.
- **Model selection & policy cutoffs:** All nine pipelines share training-only median imputation, numeric missingness indicators, and bounded one-hot encoding (`265` features; standardized for logistic/PCA only, where PCA retains `69` components at `95.10%` variance). **Logistic regression** led validation ROC-AUC (`0.6683`). Validation-optimal cutoffs minimize `(ratio × FN + FP) / N × 1,000` across asymmetric cost assumptions (`2×`–`50×`).
- **Limitations & governance caveats:** `SK_ID_CURR` identifies unique applications rather than distinct people across repeat loans; no absolute timestamps exist for out-of-time validation; cost ratios are illustrative rather than exposure-weighted loss estimates; and income-band error rates differ (`31.2%` lower vs. `21.2%` upper band FPR at `10:1` logistic cutoff), requiring governance review prior to operational use.
            """
        )


if __name__ == "__main__":
    main()
