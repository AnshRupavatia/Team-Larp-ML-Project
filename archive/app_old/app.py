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
    ARTIFACTS_ENV, AUDIT_MODELS, DEFAULT_DEMO_RUN, INPUT_SCHEMA_FILE, METRICS_FILE, MODELS, MODELS_SUBDIR, RUN_METADATA_FILE,
)
from loan_default.data import DATASET_PROFILES, clean_sentinels
from loan_default.models import positive_scores

ARTIFACTS = Path(os.environ.get(ARTIFACTS_ENV, str(DEFAULT_DEMO_RUN)))
DISPLAY_NAMES = {model: model.replace("_", " ").title() for model in AUDIT_MODELS}
DISPLAY_NAMES.update(xgboost="XGBoost", lightgbm="LightGBM", catboost="CatBoost", adaboost="AdaBoost",
                     pca_logistic="PCA + logistic regression", logistic_reference="Logistic regression")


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


def pipeline_for(model_id):
    path = ARTIFACTS / MODELS_SUBDIR / f"{model_id}.joblib"
    return load_pipeline(path, path.stat().st_mtime_ns)


def choose_upload():
    st.session_state["score_source"] = "upload"


def editable_example(sample, schema):
    with st.expander("Enter application features", expanded=True):
        st.caption("Other fields use the values in the example CSV. Clear a field to use the model’s missing-value handling.")
        edited = sample.copy()
        left, right = st.columns(2)
        for column, field, label in (
            (left, "AMT_INCOME_TOTAL", "Income"),
            (right, "DAYS_EMPLOYED", "Employment days (negative for past start dates)"),
        ):
            default = sample.at[0, field]
            edited[field] = column.text_input(label, "" if pd.isna(default) else str(default))
        for column, field, label in ((left, "NAME_CONTRACT_TYPE", "Contract type"), (right, "NAME_INCOME_TYPE", "Income type")):
            allowed = schema["categorical_features"][field]["allowed_categories"]
            edited[field] = column.selectbox(label, [*allowed, ""], format_func=lambda value: value or "(missing)")
        return edited


def explain_row(raw, schema, pipeline, model_id):
    inputs = prepare_inputs(raw.iloc[:1], schema)
    if model_id == "xgboost":
        from xgboost import DMatrix

        encoded = pipeline[0].transform(inputs)
        values = pipeline["classifier"].get_booster().predict(DMatrix(encoded, nthread=2), pred_contribs=True)[0, :-1]
        table = pd.DataFrame({"feature": pipeline[0].get_feature_names_out(), "contribution": values})
        caption = "TreeSHAP for the first submitted row. Contributions are in raw model log-odds."
    else:
        baseline = prepare_inputs(demo_row(schema), schema)
        original = positive_scores(pipeline, inputs)[0]
        features = schema["feature_names"]
        variants = pd.concat([inputs] * len(features), ignore_index=True)
        for index, feature in enumerate(features):
            variants.at[index, feature] = baseline.at[0, feature]
        table = pd.DataFrame({
            "feature": features, "contribution": original - positive_scores(pipeline, variants),
        })
        caption = "First row: score change when each field is individually replaced by the example value."
    st.caption(caption)
    top = table["contribution"].abs().nlargest(7).index
    st.bar_chart(table.loc[top].set_index("feature"))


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
    suite = tuple(meta.get("model_ids", MODELS))
    if suite not in (MODELS, AUDIT_MODELS):
        st.error("The model bundle specifies an unsupported model suite.")
        return
    models = [model for model in suite if (ARTIFACTS / MODELS_SUBDIR / f"{model}.joblib").is_file()]
    if not models:
        st.error("No saved model files found. Train the pipelines before starting the demo.")
        return

    model_id = st.selectbox("Model", models, format_func=DISPLAY_NAMES.get)
    threshold = float(meta["threshold"])
    sample = demo_row(schema)
    audited = suite == AUDIT_MODELS
    if audited:
        threshold = st.slider("Flag threshold", 0.0, 1.0, threshold, 0.01)
        grid_path = ARTIFACTS / "validation_cost_grid.csv"
        if grid_path.is_file():
            ratio = st.selectbox("Missed adverse : false flag cost", [2, 5, 10, 20, 50], index=2)
            grid = pd.read_csv(grid_path)
            matching = grid[(grid.model_id == model_id) & (grid.ratio == ratio)]
            cost = matching.loc[(matching.threshold - threshold).abs().idxmin(), "cost_per_1000"]
            st.metric("Validation cost per 1,000 applications", f"{cost:.1f} units")
        edited = editable_example(sample, schema)
        compare = st.checkbox("Compare all models on the first row")
        explain = st.checkbox("Explain the first row")
    st.download_button("Download example CSV", sample.to_csv(index=False), "example.csv", "text/csv", on_click="ignore")
    upload = st.file_uploader("Borrower input CSV", type="csv", on_change=choose_upload if audited else None)
    use_sample = st.button("Score example")
    use_edited = audited and st.button("Score entered features")
    if audited and (use_sample or use_edited):
        st.session_state["score_source"] = "sample" if use_sample else "edited"
    source = st.session_state.get("score_source") if audited else "sample" if use_sample else "upload"
    if source in ("sample", "edited") or (source == "upload" and upload is not None):
        try:
            raw = edited if source == "edited" else sample if source == "sample" else read_uploaded_csv(upload.getvalue())
            if source == "edited" and (prepare_inputs(raw, schema)["AMT_INCOME_TOTAL"] < 0).any():
                raise ValueError("Income must be zero or positive.")
            pipeline = pipeline_for(model_id)
            result = score_input(raw, schema, pipeline, threshold)
            if audited:
                result["decision"] = np.where(result.flag_at_threshold, "Flag for review", "Pass screen")
                result["risk_category"] = np.where(result.flag_at_threshold, "Elevated", "Below cutoff")
                st.caption("Score is the pipeline’s raw predicted probability for payment difficulties.")
                st.caption(f"Scored {len(result):,} application rows")
            st.caption(f"Flag threshold {threshold:.2f}")
            st.dataframe(result, hide_index=True)
            st.download_button("Download scores", result.to_csv(index=False), "scores.csv", "text/csv", on_click="ignore")
            if audited and compare:
                rows = []
                for name in models:
                    score = score_input(raw.iloc[:1], schema, pipeline_for(name), threshold)["score"].iat[0]
                    rows.append({"model": DISPLAY_NAMES[name], "score": score, "flag_at_threshold": score >= threshold})
                st.subheader("First-row comparison")
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            if audited and explain:
                st.subheader(f"{DISPLAY_NAMES[model_id]} explanation")
                explain_row(raw, schema, pipeline, model_id)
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
            if audited:
                with st.expander(f"{split.title()} ROC and confusion matrices"):
                    for name in ("roc", "confusion_matrices"):
                        image = ARTIFACTS / split / f"{name}.png"
                        if image.is_file():
                            st.image(str(image))
            break


if __name__ == "__main__":
    main()
