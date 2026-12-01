"""Views of the published benchmark, validation policies, and explanations."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.charts import outcome_histogram, plot, rank_curves
from app.components import INK, TEAL, cards, chart, heading, published_figure
from app.diagnostics import model_efficiency, read_columns
from app.services import (
    DISPLAY_NAMES, EVIDENCE, artifact, comparison_curves, feature_weights, grouped_summary,
    pipeline_for, policy_grid, report_table, validation_cost,
)
from loan_default.config import AUDIT_SPLITS, MODELS_SUBDIR

REPOSITORY = "https://github.com/AnshRupavatia/Team-Larp-ML-Project"


def labelled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(model=frame.model_id.map(DISPLAY_NAMES)).drop(columns="model_id")


def number(label: str, digits: int = 4):
    return st.column_config.NumberColumn(label, format=f"%.{digits}f")


def confusion(row: pd.Series) -> None:
    matrix = pd.DataFrame({
        "predicted": ["0 · Clear", "1 · Adverse", "0 · Clear", "1 · Adverse"],
        "observed": ["0 · Clear", "0 · Clear", "1 · Adverse", "1 · Adverse"],
        "count": [row.tn, row.fp, row.fn, row.tp],
        "outcome": ["True negative", "False positive", "False negative", "True positive"],
    })
    axes = alt.Chart(matrix).encode(x=alt.X("predicted:N", title="Predicted class"),
                                    y=alt.Y("observed:N", title="Observed class"))
    boxes = axes.mark_rect(cornerRadius=6).encode(
        color=alt.Color("count:Q", scale=alt.Scale(range=["#edf6f4", TEAL]), legend=None),
        tooltip=["outcome:N", alt.Tooltip("count:Q", format=",d")],
    )
    labels = axes.mark_text(fontSize=16, fontWeight=700).encode(
        text=alt.Text("count:Q", format=",d"),
        color=alt.condition(alt.datum.count > matrix["count"].max() / 2, alt.value("white"), alt.value(INK)),
    )
    chart(boxes + labels, 200)


def performance(run: Path, model: str, summary: dict) -> None:
    heading("Model performance", "Compare the nine trained pipelines using the held-out benchmark.")
    frame = report_table("test_metrics")
    best = frame.roc_auc.idxmax()
    cards([
        ("Held-out leader", DISPLAY_NAMES[frame.at[best, "model_id"]], "Ranked by test ROC AUC"),
        ("ROC AUC", f"{frame.at[best, 'roc_auc']:.4f}", "Held-out leader"),
        ("Average precision", f"{frame.at[best, 'average_precision']:.4f}", "Held-out leader"),
        ("Decision cutoff", f"{frame.threshold.iloc[0]:.2f}", "Fixed for reported flags"),
    ])
    ranking, decisions, calibration, efficiency = st.tabs(["Ranking", "Confusion", "Calibration", "Efficiency"])
    with ranking:
        st.subheader("Held-out comparison")
        metrics = ["roc_auc", "average_precision", "precision", "recall", "f1", "balanced_accuracy", "mcc", "brier"]
        display = labelled(frame).set_index("model")[metrics].sort_values("roc_auc", ascending=False)
        styled = (display.style.highlight_max(subset=["roc_auc", "average_precision"], props="background-color:#e0f4ec;color:#125247;font-weight:700")
                  .highlight_min(subset=["brier"], props="background-color:#e0f4ec;color:#125247;font-weight:700"))
        st.dataframe(styled, column_config={
            "model": "Pipeline", "roc_auc": number("ROC AUC"), "average_precision": number("Average precision"),
            "precision": number("Precision"), "recall": number("Recall"), "f1": number("F1"),
            "balanced_accuracy": number("Balanced accuracy"), "mcc": number("MCC"), "brier": number("Brier loss"),
        })
        st.caption("Highlights mark the ranking and Brier leaders. Precision is undefined when a model flags zero rows.")
        choice = st.radio("Curve", ("ROC", "Precision–recall"), horizontal=True)
        path = run / "test_predictions.csv"
        if path.is_file():
            data = comparison_curves(path, path.stat().st_mtime_ns)
            data = data.loc[data.curve.eq(choice)]
            plot(rank_curves(data, choice, frame, model), key="ranking-curves", height=395)
            st.caption("The dashed line shows random ranking. Click a legend entry to toggle a curve. The sidebar model is emphasized.")
        else:
            st.info("Reproduce the held-out predictions to enable interactive curves. The published curves are shown below when available.")
            name = "roc" if choice == "ROC" else "precision_recall"
            published_figure(f"{name}.png", f"Published held-out {choice} curves")
    with decisions:
        selected = st.selectbox("Confusion matrix model", frame.model_id.tolist(), index=frame.model_id.tolist().index(model),
                                format_func=DISPLAY_NAMES.get, key="matrix_model", persist_state="session")
        row = frame.loc[frame.model_id.eq(selected)].iloc[0]
        st.subheader(f"{DISPLAY_NAMES[selected]} · held-out outcomes")
        left, right = st.columns([1, 1.25])
        with left:
            confusion(row)
        with right:
            path = run / "test_predictions.csv"
            if path.is_file():
                scores = read_columns(path, ("model_id", "y_true", "score"), path.stat().st_mtime_ns)
                selected_scores = scores.loc[scores.model_id.eq(selected)].rename(columns={"y_true": "target"})
                distribution = outcome_histogram(selected_scores, "score", "Raw model score")
                distribution.add_vline(x=float(row.threshold), line_dash="dot", annotation_text=f"Cutoff {row.threshold:.2f}")
                distribution.update_xaxes(tickformat=".0%")
                plot(distribution, key="held-out-score-distribution", height=285)
            else:
                st.info("Reproduce the held-out predictions to view the score distribution. The published counts remain available.")
        st.caption(f"Fixed benchmark cutoff {row.threshold:.2f}. The interactive screening threshold is used on the scoring pages.")
    with calibration:
        st.subheader("Probability calibration")
        data = report_table("calibration")
        values = data.loc[data.model_id.eq(model), ["method", "brier", "log_loss"]]
        st.dataframe(values, hide_index=True, column_config={"method": "Method", "brier": number("Brier loss"),
                    "log_loss": number("Log loss")})
        published_figure("calibration.png", "Published holdout reliability diagrams for all models")
        st.caption("Calibration maps were fit on validation. The screening tool shows raw pipeline scores.")
    with efficiency:
        st.subheader("Runtime and stability")
        model_efficiency()
        with st.expander("Cross-validation stability"):
            if not (EVIDENCE / "tables" / "cv_search.csv").is_file():
                st.info("Published cross-validation scores are unavailable in this checkout.")
                return
            data = labelled(report_table("cv_search").loc[lambda rows: rows.selected])
            st.dataframe(data[["model", "folds", "roc_auc_mean", "roc_auc_std"]], hide_index=True,
                         column_config={"model": "Model", "folds": "Folds", "roc_auc_mean": number("Mean ROC AUC"),
                                        "roc_auc_std": number("ROC AUC SD")})
            st.caption(f"Validation of tuning candidates used the training cohort and seed {summary['seed']}.")


def policy(run: Path, model: str, ratio: int, cutoff: float) -> None:
    heading("Cost-sensitive policy", "Explore the trade-off between missed adverse outcomes and unnecessary flags.")
    grid = artifact(run / "validation_cost_grid.csv")
    curve = policy_grid(grid, model, ratio)
    policies = report_table("policies")
    selected = policies.loc[(policies.model_id == model) & (policies.ratio == ratio)].copy()
    optimal = selected.loc[selected.policy.eq("validation optimum")].iloc[0]
    threshold = float(optimal.threshold)
    cards([
        ("Selected model", DISPLAY_NAMES[model], "Change from the sidebar"),
        ("Cost ratio", f"{ratio}:1", "Missed adverse outcome vs. false flag"),
        ("Validation optimum", "Approve all" if np.isnan(threshold) else f"{threshold:.4f}", "Exact frozen policy cutoff"),
        ("Held-out cost", f"{optimal.cost_per_1000:,.2f}", "Simulated units per 1,000 at validation optimum"),
    ])
    st.subheader("Expected cost by threshold")
    line = alt.Chart(curve).mark_line(color=TEAL, strokeWidth=3).encode(
        x=alt.X("threshold:Q", title="Decision threshold", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("cost_per_1000:Q", title="Validation cost per 1,000", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("cost_per_1000:Q", title="Cost per 1,000", format=".2f")],
    )
    markers = pd.DataFrame({"threshold": [cutoff], "marker": ["Interactive cutoff"]})
    if not np.isnan(threshold):
        markers.loc[len(markers)] = [threshold, "Exact validation optimum"]
    rules = alt.Chart(markers).mark_rule(strokeWidth=2, strokeDash=[5, 4]).encode(
        x="threshold:Q", color=alt.Color("marker:N", title=None, scale=alt.Scale(range=["#b26a34", "#2c6580"])),
        tooltip=[alt.Tooltip("marker:N"), alt.Tooltip("threshold:Q", format=".4f")],
    )
    chart(line + rules, 300)
    st.caption(f"The {cutoff:.2%} slider setting costs {validation_cost(grid, model, ratio, cutoff):,.1f} validation units per 1,000. The line uses 0.01 grid increments.")
    st.subheader("Held-out policy comparison")
    st.dataframe(
        selected[["policy", "threshold", "approval_rate", "missed_adverse", "false_flags", "cost_per_1000"]],
        hide_index=True, column_config={
            "policy": "Policy", "threshold": number("Cutoff"),
            "approval_rate": st.column_config.NumberColumn("Approval rate", format="percent"),
            "missed_adverse": "Missed adverse", "false_flags": "False flags", "cost_per_1000": number("Cost / 1,000", 2),
        },
    )
    st.subheader("Cost-ratio sensitivity")
    sensitivity = policies.loc[(policies.model_id == model) & policies.policy.eq("validation optimum")]
    sensitivity = sensitivity.assign(cutoff_label=sensitivity.threshold.map(lambda x: "Approve all" if pd.isna(x) else f"{x:.4f}"))
    chart(alt.Chart(sensitivity).mark_line(point=alt.OverlayMarkDef(filled=True, size=75), color=TEAL).encode(
        x=alt.X("ratio:O", title="Missed adverse : false flag cost", sort="ascending"),
        y=alt.Y("threshold:Q", title="Frozen validation cutoff", axis=alt.Axis(format="%")),
        tooltip=["ratio:O", alt.Tooltip("cutoff_label:N", title="Frozen cutoff")],
    ), 180)
    st.caption("Costs are illustrative units. A missing cutoff represents approve all.")


def explainability(run: Path, model: str) -> None:
    heading("Explainability", f"Inspect the global feature patterns for {DISPLAY_NAMES[model]}.")
    pipeline = pipeline_for(run, model)
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.subheader("Global feature importance")
        ranking = feature_weights(pipeline)
        chart(alt.Chart(ranking).mark_bar(color=TEAL, cornerRadiusEnd=4).encode(
            x=alt.X("importance:Q", title="Importance within model"), y=alt.Y("feature:N", title=None, sort="-x"),
            tooltip=["feature:N", alt.Tooltip("importance:Q", format=".4f")],
        ), 290)
        st.caption("Tree models use native importance. Logistic models use absolute encoded coefficients, including back-projection for PCA.")
    with right, st.container(border=True):
        st.subheader("SHAP summary")
        data = AUDIT_SPLITS / "test_borrowers.csv"
        if model == "xgboost" and (EVIDENCE / "tables" / "xgboost_shap.csv").is_file():
            values = report_table("xgboost_shap").head(10).rename(columns={"encoded_feature": "feature", "mean_absolute_shap": "impact"})
            caption = "Published XGBoost TreeSHAP magnitudes on the held-out sample, in raw log-odds."
            unit = "Mean absolute TreeSHAP"
        elif model != "xgboost" and data.is_file():
            file = run / MODELS_SUBDIR / f"{model}.joblib"
            with st.spinner("Preparing the cached SHAP summary…"):
                values = grouped_summary(run, model, data, data.stat().st_mtime_ns, file.stat().st_mtime_ns)
            caption = "Exact grouped Shapley values on 24 seeded held-out rows relative to the example baseline. Five encoded inputs are displayed individually and the rest as one group."
            unit = "Mean absolute contribution · percentage points"
        else:
            st.info("The published SHAP summary or prepared held-out split is unavailable. The fitted importance chart remains available.")
            return
        chart(alt.Chart(values).mark_bar(color="#296a80", cornerRadiusEnd=4).encode(
            x=alt.X("impact:Q", title=unit), y=alt.Y("feature:N", title=None, sort="-x"),
            tooltip=["feature:N", alt.Tooltip("impact:Q", format=".5f")],
        ), 280)
        st.caption(caption)
    st.caption("An importance or contribution measures the model’s behaviour. It does not establish a causal risk factor.")


def methodology(summary: dict, models: list[str]) -> None:
    heading("About & methodology", "Dataset, evaluation design, and limitations.")
    with st.container(border=True):
        st.subheader("Data source and outcome")
        st.write(f"The Home Credit application file contains {summary['raw_rows']:,} labelled applications. "
                 f"The benchmark uses {summary['retained_borrowers']:,} unique application records and "
                 f"{summary['retained_feature_count']} retained predictors. The target is payment difficulty.")
        st.caption("The source does not identify repeat applicants or disclose the exact target horizon.")
        st.link_button("Home Credit dataset", "https://www.kaggle.com/competitions/home-credit-default-risk/data")
    with st.container(border=True):
        st.subheader("Training and evaluation")
        splits = summary["split_counts"]
        st.write(f"{splits['train']:,} training, {splits['validation']:,} validation and {splits['test']:,} held-out rows. "
                 "The fitted pipelines use training-only preprocessing. Six fields with uncertain availability were excluded. "
                 "Model selection and policy thresholds used validation data.")
        st.caption("Model suite · " + ", ".join(DISPLAY_NAMES[name] for name in models))
    with st.container(border=True):
        st.subheader("Scope")
        st.write("Team Larp built this course project on a single anonymized lender cohort. "
                 "The app is for educational use. Real deployment would require later-cohort validation, verified feature timing and governance.")
        left, right = st.columns(2)
        left.link_button("Repository README", f"{REPOSITORY}#readme")
        right.link_button("Technical report", f"{REPOSITORY}/blob/main/docs/report/REPORT.pdf")
