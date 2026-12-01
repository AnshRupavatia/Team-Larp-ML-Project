"""RiskLens Streamlit entry point."""

import os
from pathlib import Path
import sys

import streamlit as st

if __name__ == "__main__":
    # Streamlit places the directory of the script ahead of the project package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analytics import explainability, methodology, performance, policy
from app.components import ASSETS, assessment, batch_scoring, footer, init_theme, overview, wordmark
from app.diagnostics import data_insights, error_analysis
from app.services import DISPLAY_NAMES, EVIDENCE, artifact, demo_row, pipeline_for, run_schema
from app.services import prepare_inputs, read_uploaded_csv, score_input  # Public CSV helpers retained for existing callers.
from loan_default.config import (
    ARTIFACTS_ENV, AUDIT_MODELS, AUDIT_RUN, DEFAULT_DEMO_RUN, METRICS_FILE,
    MODELS, MODELS_SUBDIR, RUN_METADATA_FILE,
)

PAGES = ("Overview", "Risk assessment", "Batch scoring", "Data & PCA", "Model performance",
         "Error analysis", "Cost-sensitive policy", "Explainability", "About & methodology")


def legacy_scores(run: Path, schema: dict, models: list[str], cutoff: float) -> None:
    """Read the original seven-model bundle and its existing CSV workflow."""
    st.title("Loan Risk Benchmarks")
    model = st.selectbox("Model", models, format_func=DISPLAY_NAMES.get)
    sample = demo_row(schema)
    st.download_button("Download example CSV", sample.to_csv(index=False), "example.csv", "text/csv", on_click="ignore")
    upload = st.file_uploader("Borrower input CSV", type="csv")
    use_example = st.button("Score example")
    if use_example or upload is not None:
        try:
            raw = sample if use_example else read_uploaded_csv(upload.getvalue())
            result = score_input(raw, schema, pipeline_for(run, model), cutoff)
            st.caption(f"Flag threshold {cutoff:.2f}")
            st.dataframe(result, hide_index=True)
            st.download_button("Download scores", result.to_csv(index=False), "scores.csv", "text/csv", on_click="ignore")
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    for split in ("test", "validation"):
        path = run / split / METRICS_FILE
        if path.is_file():
            st.subheader(f"{split.title()} benchmark")
            st.dataframe(artifact(path)[["model_id", "roc_auc", "average_precision", "precision", "recall", "f1"]],
                         hide_index=True)
            break


def main() -> None:
    st.set_page_config(page_title="RiskLens | Credit risk workspace", page_icon=str(ASSETS / "risklens.svg"),
                       layout="wide", initial_sidebar_state="auto")
    init_theme()
    default = AUDIT_RUN if (AUDIT_RUN / RUN_METADATA_FILE).is_file() else DEFAULT_DEMO_RUN
    run = Path(os.environ.get(ARTIFACTS_ENV, str(default)))
    try:
        metadata = artifact(run / RUN_METADATA_FILE)
        schema = run_schema(run, metadata)
    except (OSError, KeyError):
        st.title("RiskLens")
        st.info("Generate the audited pipeline bundle using the README commands, then reload.")
        return
    except ValueError as error:
        st.error(f"The model bundle cannot be loaded. {error}")
        return
    suite = tuple(metadata.get("model_ids", MODELS))
    models = [name for name in suite if (run / MODELS_SUBDIR / f"{name}.joblib").is_file()]
    if suite not in (AUDIT_MODELS, MODELS) or not models:
        st.error("This directory does not contain a supported model bundle. See the README setup commands.")
        return
    if suite == MODELS:
        legacy_scores(run, schema, models, float(metadata["threshold"]))
        return
    if len(models) != len(suite) or not (run / "validation_cost_grid.csv").is_file():
        st.error("The audited bundle is incomplete. Run the training and evaluation commands in README.")
        return

    summary = artifact(EVIDENCE / "tables" / "run_summary.json")
    ratios = sorted(artifact(run / "validation_cost_grid.csv")["ratio"].unique().tolist())
    with st.sidebar:
        wordmark()
        st.radio("Workspace", PAGES, key="workspace", label_visibility="collapsed")
        st.divider()
        st.markdown("**Screening settings**")
        defaults = list(models)
        selected = defaults.index(summary["selected_model"])
        model = st.selectbox("Model", defaults, index=selected, format_func=DISPLAY_NAMES.get, key="working_model")
        cutoff = st.slider("Flag threshold", 0.0, 1.0, float(metadata["threshold"]), step=.01, format="%.2f")
        ratio = st.select_slider("Missed adverse : false flag cost", ratios, value=10 if 10 in ratios else ratios[0],
                                 format_func=lambda value: f"{value}:1")
        st.caption("Threshold and cost settings apply to scoring and policy exploration.")

    destinations = {
        "Overview": lambda: overview(summary),
        "Risk assessment": lambda: assessment(run, schema, model, cutoff, ratio, models),
        "Batch scoring": lambda: batch_scoring(run, schema, model, cutoff, models),
        "Data & PCA": lambda: data_insights(summary, float(metadata["model_settings"]["pca_variance"])),
        "Model performance": lambda: performance(run, model, summary),
        "Error analysis": lambda: error_analysis(run, model, cutoff),
        "Cost-sensitive policy": lambda: policy(run, model, ratio, cutoff),
        "Explainability": lambda: explainability(run, model),
        "About & methodology": lambda: methodology(summary, models),
    }
    try:
        destinations[st.session_state.workspace]()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"This view could not load. {exc}")
    footer()


if __name__ == "__main__":
    main()
