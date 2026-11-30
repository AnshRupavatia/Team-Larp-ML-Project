"""Streamlit demo for the saved loan-risk benchmark pipelines."""

import csv
from io import StringIO
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from loan_default.config import (
    ARTIFACTS_ENV, DEFAULT_DEMO_RUN, INPUT_SCHEMA_FILE, METRICS_FILE, MODELS, MODELS_SUBDIR, RUN_METADATA_FILE,
)
from loan_default.data import DATASET_PROFILES, clean_sentinels
from loan_default.models import positive_scores

ARTIFACTS = Path(os.environ.get(ARTIFACTS_ENV, str(DEFAULT_DEMO_RUN)))
DISPLAY_NAMES = {model: model.replace("_", " ").title() for model in MODELS}


def prepare_inputs(raw, schema):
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
    content = payload.decode("utf-8-sig")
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


def main():
    st.set_page_config(page_title="Loan Risk Benchmarks", layout="wide")
    st.title("Loan Risk Benchmarks")
    st.caption("Course demo · Compare model scores for payment difficulties.")
    try:
        schema = json.loads((ARTIFACTS / INPUT_SCHEMA_FILE).read_text(encoding="utf-8"))
        meta = json.loads((ARTIFACTS / RUN_METADATA_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("Generate the trained artifacts with the commands in the README, then reload.")
        return
    models = [model for model in MODELS if (ARTIFACTS / MODELS_SUBDIR / f"{model}.joblib").is_file()]
    if not models:
        st.error("No saved model files found. Train the pipelines before starting the demo.")
        return

    model_id = st.selectbox("Model", models, format_func=DISPLAY_NAMES.get)
    threshold = float(meta["threshold"])
    sample = demo_row(schema)
    st.download_button("Download example CSV", sample.to_csv(index=False), "example.csv", "text/csv", on_click="ignore")
    upload = st.file_uploader("Borrower input CSV", type="csv")
    use_sample = st.button("Score example")
    if upload is not None or use_sample:
        try:
            raw = sample if upload is None or use_sample else read_uploaded_csv(upload.getvalue())
            path = ARTIFACTS / MODELS_SUBDIR / f"{model_id}.joblib"
            result = score_input(raw, schema, load_pipeline(path, path.stat().st_mtime_ns), threshold)
            st.caption(f"Flag threshold {threshold:.2f}")
            st.dataframe(result, hide_index=True)
            st.download_button("Download scores", result.to_csv(index=False), "scores.csv", "text/csv", on_click="ignore")
        except (OSError, ValueError) as exc:
            st.error(str(exc))

    for split in ("test", "validation"):
        metrics = ARTIFACTS / split / METRICS_FILE
        if metrics.is_file():
            st.subheader(f"{split.title()} benchmark")
            frame = pd.read_csv(metrics)
            st.dataframe(
                frame[["model_id", "roc_auc", "average_precision", "precision", "recall", "f1"]],
                hide_index=True,
            )
            break


if __name__ == "__main__":
    main()
