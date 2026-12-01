"""Training data, efficiency trade-offs, and held-out error analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.charts import ORANGE, OUTCOMES, RED, TEAL, heatmap, outcome_histogram, plot
from app.components import cards, heading
from app.services import DISPLAY_NAMES, EVIDENCE, artifact, report_table
from loan_default.config import AUDIT_SPLITS

FEATURES = {
    "AMT_INCOME_TOTAL": "Annual income",
    "DAYS_EMPLOYED": "Employment (years)",
    "DAYS_BIRTH": "Age (years)",
    "CNT_CHILDREN": "Children",
    "CNT_FAM_MEMBERS": "Household size",
    "REGION_POPULATION_RELATIVE": "Region density",
    "HOUR_APPR_PROCESS_START": "Application hour",
    "DAYS_REGISTRATION": "Registration age",
    "DAYS_ID_PUBLISH": "ID age",
    "OBS_30_CNT_SOCIAL_CIRCLE": "Social-circle observations",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Annual bureau inquiries",
    "target": "Payment difficulty",
}
GROUPS = {
    "income_band": "Income band",
    "employment_years_band": "Employment tenure",
    "NAME_CONTRACT_TYPE": "Contract type",
    "NAME_INCOME_TYPE": "Income type",
    "NAME_EDUCATION_TYPE": "Education",
}
RESOURCES = {"fit_seconds": "Training time · seconds", "inference_ms_per_1000": "Warm inference · ms / 1,000",
             "model_size_mib": "Saved pipeline · MiB", "incremental_peak_rss_mib": "Peak RSS increase · MiB"}
PUBLISHED, FIXED, EXPLORATORY = "Validation review cutoffs", "Fixed benchmark cutoff", "Sidebar cutoff"


@st.cache_data(show_spinner=False)
def read_columns(path: Path, columns: tuple[str, ...], revision: int) -> pd.DataFrame:
    return pd.read_csv(path, usecols=list(columns), dtype={"borrower_id": "string"})


def data_insights(summary: dict, pca_target: float) -> None:
    heading("Data & PCA", "Explore the training cohort, feature distributions, and retained PCA variance.")
    eda = artifact(EVIDENCE / "figures" / "eda" / "eda_summary.json")
    counts = [eda["n_non_adverse"], eda["n_adverse"]]
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.subheader("Training outcome balance")
        balance = go.Figure(go.Bar(
            x=list(OUTCOMES.values()), y=counts, marker_color=[TEAL, ORANGE],
            text=[f"{n:,} · {n / sum(counts):.1%}" for n in counts], textposition="outside",
            hovertemplate="%{x}<br>%{y:,} applications<extra></extra>",
        ))
        balance.update_yaxes(title="Applications", range=[0, max(counts) * 1.18])
        plot(balance, key="class-balance", height=270)
    with right, st.container(border=True):
        st.subheader("Dataset snapshot")
        st.metric("Training applications", f"{eda['n_train']:,}")
        st.metric("Observed payment difficulty", f"{eda['adverse_rate']:.2%}")
        st.caption(f"{summary['numeric_features']} numeric and {summary['categorical_features']} categorical predictors were retained.")
        st.caption("The outcome comes from Home Credit’s payment-difficulty label.")
    st.subheader("Feature distributions by outcome")
    train_path = AUDIT_SPLITS / "train_borrowers.csv"
    if train_path.is_file():
        feature = st.selectbox("Feature to explore", [name for name in FEATURES if name != "target"],
                               format_func=FEATURES.get, key="training-feature")
        frame = read_columns(train_path, (feature, "target"), train_path.stat().st_mtime_ns)
        if feature in ("DAYS_BIRTH", "DAYS_EMPLOYED"):
            frame[feature] = -frame[feature] / 365.25
        plot(outcome_histogram(frame, feature, FEATURES[feature], clip=True), key="feature-distribution", height=285)
        medians = frame.groupby("target")[feature].median()
        st.caption(f"Median for all other cases {medians.get(0, float('nan')):,.2f}. "
                   f"Median for payment difficulty {medians.get(1, float('nan')):,.2f}. "
                   "The chart omits missing values and shows the central 98% of the combined distribution.")
    else:
        st.image(str(EVIDENCE / "figures" / "eda" / "feature_distributions.png"), caption="Published training feature distributions")
    st.subheader("Feature relationships and PCA")
    correlation, variance = st.tabs(["Correlation heatmap", "PCA variance"])
    with correlation:
        matrix = report_table("correlation").set_index("Unnamed: 0")
        labels = [FEATURES.get(name, name) for name in matrix.columns]
        plot(heatmap(matrix, labels, correlation=True), key="training-correlation", height=450)
        st.caption("Pearson correlations for the published training feature subset.")
    with variance:
        pca = report_table("pca_variance")
        figure = make_subplots(specs=[[{"secondary_y": True}]])
        figure.add_trace(go.Bar(
            x=pca.component, y=pca.explained_variance_ratio, name="Per component", marker_color="#9bcfc1",
            hovertemplate="Component %{x}<br>%{y:.2%} variance<extra></extra>",
        ), secondary_y=False)
        figure.add_trace(go.Scatter(
            x=pca.component, y=pca.cumulative_explained_variance, name="Cumulative",
            mode="lines", line=dict(color=TEAL, width=3),
            hovertemplate="Component %{x}<br>%{y:.2%} cumulative variance<extra></extra>",
        ), secondary_y=True)
        figure.add_hline(y=pca_target, secondary_y=True, line_color=ORANGE, line_dash="dot",
                         annotation_text=f"{pca_target:.0%} target", annotation_position="bottom right")
        figure.update_xaxes(title="Principal component")
        figure.update_yaxes(title="Variance per component", tickformat=".0%", secondary_y=False)
        figure.update_yaxes(title="Cumulative variance", tickformat=".0%", range=[0, 1.03], secondary_y=True)
        plot(figure, key="variance", height=330)
        st.caption(f"The fitted pipeline retains {int(pca.component.iloc[-1])} components and "
                   f"{pca.cumulative_explained_variance.iloc[-1]:.2%} of encoded training variance.")


def pareto_points(frame: pd.DataFrame, cost: str, accuracy: str) -> pd.Series:
    """Keep every point with no strictly better competitor in either dimension."""
    x, y = frame[cost].to_numpy(), frame[accuracy].to_numpy()
    better = (x[:, None] <= x) & (y[:, None] >= y) & ((x[:, None] < x) | (y[:, None] > y))
    return pd.Series(~better.any(axis=0), index=frame.index)


def model_efficiency() -> None:
    frame = report_table("efficiency").merge(
        report_table("test_metrics")[["model_id", "roc_auc", "average_precision"]],
        on="model_id", validate="one_to_one",
    )
    frame["Model"] = frame.model_id.map(DISPLAY_NAMES)
    left, right = st.columns(2)
    cost = left.selectbox("Resource measure", list(RESOURCES)[:3], format_func=RESOURCES.get)
    metric_labels = {"roc_auc": "Held-out ROC AUC", "average_precision": "Held-out average precision"}
    metric = right.selectbox("Ranking metric", metric_labels, format_func=metric_labels.get)
    frontier = pareto_points(frame, cost, metric)
    tradeoffs = frame.loc[frontier].sort_values(cost)
    figure = go.Figure(go.Scatter(
        x=tradeoffs[cost], y=tradeoffs[metric], mode="lines", name="Pareto frontier",
        line=dict(color=TEAL, dash="dot"), hoverinfo="skip",
    ))
    for selected, label, color in ((~frontier, "Other pipelines", "#849b97"), (frontier, "Pareto-optimal", TEAL)):
        rows = frame.loc[selected]
        figure.add_trace(go.Scatter(
            x=rows[cost], y=rows[metric], text=rows.Model, name=label,
            mode="markers+text" if label == "Pareto-optimal" else "markers",
            textposition="top center", textfont_size=11, marker=dict(color=color, size=11),
            hovertemplate="%{text}<br>Resource %{x:,.3f}<br>Ranking score %{y:.4f}<extra></extra>",
        ))
    figure.update_xaxes(title=f"{RESOURCES[cost]} (log scale)", type="log")
    figure.update_yaxes(title=metric_labels[metric], tickformat=".3f")
    plot(figure, key="efficiency-frontier", height=345)
    st.caption("A pipeline lies on the frontier when no alternative uses less resource at equal or better ranking quality, or ranks better at equal resource cost.")
    columns = {"Model": "Pipeline", **RESOURCES, "trees": "Trees", "nodes": "Nodes", "lr_parameters": "Logistic coefficients"}
    st.dataframe(frame.sort_values("roc_auc", ascending=False)[list(columns)], hide_index=True,
                 column_config={column: (st.column_config.NumberColumn(label, format="%.3f") if column in RESOURCES
                                         else label) for column, label in columns.items()})
    st.caption("Resource measurements come from the published benchmark. Warm latency varies with hardware and workload.")


def error_counts(frame: pd.DataFrame, cutoff: float, group: str) -> pd.DataFrame:
    """Aggregate aligned held-out labels and scores without exposing individual rows."""
    adverse = frame.y_true.eq(1)
    flag = frame.score.ge(cutoff)
    labels = frame.assign(positive=adverse.astype(int), negative=(~adverse).astype(int),
                          fn=(adverse & ~flag).astype(int), fp=(~adverse & flag).astype(int))
    totals = labels.groupby(group, sort=False).agg(
        n=("y_true", "size"), actual_positive=("positive", "sum"), actual_negative=("negative", "sum"),
        fn=("fn", "sum"), fp=("fp", "sum"),
    ).reset_index()
    totals["false_negative_rate"] = totals.fn / totals.actual_positive.replace(0, np.nan)
    totals["false_positive_rate"] = totals.fp / totals.actual_negative.replace(0, np.nan)
    return totals


def error_rates_figure(frame: pd.DataFrame, dimension: str, counts: bool = False) -> go.Figure:
    figure = go.Figure()
    for kind, label, color, denominator in (
        ("negative", "Missed adverse cases", RED, "actual_positive"),
        ("positive", "False flags", ORANGE, "actual_negative"),
    ):
        count = "fn" if kind == "negative" else "fp"
        rate = f"false_{kind}_rate"
        figure.add_trace(go.Bar(
            x=frame[dimension].astype(str), y=frame[count if counts else rate], name=label, marker_color=color,
            customdata=frame[[count, denominator]].to_numpy(), hovertemplate=(
                "%{x}<br>%{customdata[0]:,} of %{customdata[1]:,}<br>Count %{y:,d}<extra>%{fullData.name}</extra>"
                if counts else "%{x}<br>%{customdata[0]:,} of %{customdata[1]:,}<br>Rate %{y:.1%}<extra>%{fullData.name}</extra>"
            ),
        ))
    figure.update_layout(barmode="group")
    figure.update_yaxes(title="Applications" if counts else "Share within observed class", tickformat=None if counts else ".0%")
    figure.update_xaxes(tickangle=-25 if dimension == "Model" else 0)
    return figure


def error_analysis(run: Path, model: str, cutoff: float) -> None:
    heading("Error analysis", "Compare misses, false flags, and subgroup error rates on held-out applications.")
    path = run / "test_predictions.csv"
    assignments_path = run / "slice_assignments.csv"
    modes = [PUBLISHED, FIXED]
    if path.is_file() and assignments_path.is_file():
        modes.append(EXPLORATORY)
    mode = st.radio("Evaluation cutoff", modes, horizontal=True)
    group = st.selectbox("Subgroup", GROUPS, format_func=GROUPS.get)
    if mode == EXPLORATORY:
        predictions = read_columns(path, ("borrower_id", "y_true", "score", "model_id"), path.stat().st_mtime_ns)
        assignments = read_columns(assignments_path, ("borrower_id", "split", "slice_name", "slice_value"),
                                   assignments_path.stat().st_mtime_ns)
        assignments = assignments.loc[(assignments.split == "test") & (assignments.slice_name == group)]
        selected = predictions.loc[predictions.model_id.eq(model)].merge(
            assignments[["borrower_id", "slice_value"]], on="borrower_id", validate="one_to_one",
        )
        if len(selected) != predictions.model_id.eq(model).sum():
            raise ValueError("The prepared subgroup assignments do not match the selected held-out predictions.")
        results = error_counts(predictions, cutoff, "model_id")
        results["threshold"] = cutoff
        subgroup = error_counts(selected, cutoff, "slice_value")
        st.caption("Exploratory view at the sidebar cutoff. The published review cutoffs were selected on validation.")
    else:
        results = report_table("review_capacity_metrics" if mode == PUBLISHED else "test_metrics")
        subgroup = report_table("slice_errors" if mode == PUBLISHED else "fixed_threshold_slice_errors")
        subgroup = subgroup.loc[(subgroup.model_id == model) & (subgroup.slice_name == group)]
        st.caption("Each model’s review cutoff was frozen on validation." if mode == PUBLISHED
                   else "This view uses the common threshold reported in the benchmark.")
    row = results.loc[results.model_id.eq(model)].iloc[0]
    cards([
        ("Selected model", DISPLAY_NAMES[model], "Change from the sidebar"),
        ("Decision threshold", f"{row.threshold:.4f}", "Applied to held-out scores"),
        ("Missed adverse", f"{row.fn:,}", f"{row.false_negative_rate:.1%} of adverse cases"),
        ("False flags", f"{row.fp:,}", f"{row.false_positive_rate:.1%} of all other cases"),
    ])
    counts = st.radio("Display errors as", ("Rates", "Counts"), horizontal=True) == "Counts"
    st.subheader("Compare errors across models")
    plot(error_rates_figure(results.assign(Model=results.model_id.map(DISPLAY_NAMES)), "Model", counts),
         key="all-error-rates", height=360)
    st.subheader(f"{GROUPS[group]} · {DISPLAY_NAMES[model]}")
    subgroup = subgroup.assign(slice_value=subgroup.slice_value.astype(str))
    if group == "income_band":
        subgroup = subgroup.sort_values("slice_value", key=lambda series: series.map(
            {"lower": 0, "middle": 1, "upper": 2, "missing": 3}).fillna(4))
    plot(error_rates_figure(subgroup, "slice_value", counts), key="subgroup-error-rates", height=295)
    st.caption("Hover for the numerator and denominator. Treat rates from small outcome groups cautiously.")
    with st.expander("Published model overlap and extreme-error cohorts"):
        mode = st.radio("Published matrix", ("Shared errors", "Decision disagreement"), horizontal=True)
        matrix = report_table("error_overlap" if mode == "Shared errors" else "model_disagreement").set_index("Unnamed: 0")
        plot(heatmap(matrix, [DISPLAY_NAMES[name] for name in matrix.columns]), key="error-overlap", height=390)
        st.caption("Both matrices use the published validation review cutoffs. Shared errors are measured over the union of the two models’ errors.")
        cohort = report_table("confident_error_cohorts").loc[lambda frame: frame.model_id.eq(model)]
        st.dataframe(cohort[["error_type", "n_errors", "top_examples_n", "median_score"]], hide_index=True,
                     column_config={"error_type": "Error type", "n_errors": "Total errors",
                                    "top_examples_n": "Extreme cases summarized",
                                    "median_score": st.column_config.NumberColumn("Median score", format="percent")})
        st.caption("Extreme errors are the wrong decisions farthest from each validation review cutoff. The table shows summaries for those cases.")
