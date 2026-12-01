"""Interactive analysis charts styled for the RiskLens dashboard."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.services import DISPLAY_NAMES

INK, TEAL, MUTED = "#172f31", "#08796d", "#526969"
LINE, PALE = "#dce8e4", "#e8f5f0"
ORANGE, RED = "#ad642a", "#a2323d"
PALETTE = (TEAL, "#61717c", "#3560a4", "#91604b", "#7056a6", "#bb623d", "#287891", "#4e772f", "#985370")
OUTCOMES = {0: "All other cases", 1: "Payment difficulty"}
OUTCOME_COLORS = {0: TEAL, 1: ORANGE}


def plot(figure: go.Figure, *, key: str, height: int = 340) -> None:
    figure.update_layout(
        template="plotly_white", height=height, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family="system-ui, sans-serif", size=12, color=INK),
        margin=dict(l=24, r=24, t=24, b=36),
        legend=dict(orientation="h", y=-.22, yanchor="top", font=dict(size=11)),
        hoverlabel=dict(bgcolor=INK, font_color="white"),
    )
    figure.update_xaxes(gridcolor=LINE, linecolor=LINE, automargin=True, tickfont_color=MUTED)
    figure.update_yaxes(gridcolor=LINE, linecolor=LINE, automargin=True, tickfont_color=MUTED)
    with st.container(border=True):
        st.plotly_chart(figure, width="stretch", config={"displaylogo": False, "scrollZoom": False}, key=key)


def comparison_bars(frame: pd.DataFrame, cutoff: float) -> go.Figure:
    ranked = frame.sort_values("score")
    colors = np.where(ranked.flag_at_threshold, ORANGE, TEAL)
    figure = go.Figure(go.Bar(
        x=ranked.score, y=ranked.model, orientation="h", marker_color=colors,
        text=ranked.score.map("{:.2%}".format), textposition="outside", cliponaxis=False,
        customdata=ranked.decision, hovertemplate="%{y}<br>Probability %{x:.2%}<br>%{customdata}<extra></extra>",
    ))
    maximum = max(float(ranked.score.max()), cutoff, 0.02)
    figure.add_vline(x=cutoff, line_color=INK, line_dash="dot", annotation_text=f"Cutoff {cutoff:.0%}")
    figure.update_xaxes(title="Estimated probability", tickformat=".0%", range=[0, maximum * 1.20])
    figure.update_yaxes(showgrid=False)
    return figure


def rank_curves(data: pd.DataFrame, choice: str, benchmark: pd.DataFrame, selected: str) -> go.Figure:
    roc = choice == "ROC"
    reference = float(benchmark.prevalence.iloc[0])
    figure = go.Figure(go.Scatter(
        x=[0, 1], y=[0, 1] if roc else [reference, reference],
        name="Random ranking", mode="lines", line=dict(color="#859492", dash="dash"), hoverinfo="skip",
    ))
    scores = benchmark.set_index("model_id")["roc_auc" if roc else "average_precision"]
    for index, (model, name) in enumerate(DISPLAY_NAMES.items()):
        values = data.loc[data.model.eq(name)].sort_values("order")
        if values.empty:
            continue
        figure.add_trace(go.Scatter(
            x=values.x, y=values.y, name=f"{name} · {scores.at[model]:.4f}",
            mode="lines", line=dict(color=PALETTE[index], width=3.6 if model == selected else 1.7),
            opacity=1 if model == selected else .75,
            hovertemplate=("%{fullData.name}<br>False positive rate %{x:.1%}<br>True positive rate %{y:.1%}"
                           if roc else "%{fullData.name}<br>Recall %{x:.1%}<br>Precision %{y:.1%}") + "<extra></extra>",
        ))
    figure.update_xaxes(title="False positive rate" if roc else "Recall", tickformat=".0%", range=[0, 1])
    figure.update_yaxes(title="True positive rate" if roc else "Precision", tickformat=".0%", range=[0, 1])
    return figure


def outcome_histogram(values: pd.DataFrame, column: str, x_title: str, *, clip: bool = False) -> go.Figure:
    clean = values[[column, "target"]].dropna()
    figure = go.Figure()
    if clean.empty:
        return figure
    low, high = clean[column].quantile([.01, .99]) if clip else (0, 1)
    if low == high:
        low, high = low - .5, high + .5
    edges = np.linspace(low, high, 36 if clip else 31)
    centers = (edges[:-1] + edges[1:]) / 2
    for outcome, label in OUTCOMES.items():
        group = clean.loc[clean.target.eq(outcome), column].to_numpy()
        counts, _ = np.histogram(group, bins=edges)
        share = counts / max(1, counts.sum())
        figure.add_trace(go.Scatter(
            x=centers, y=share, name=label, mode="lines", line=dict(color=OUTCOME_COLORS[outcome], width=2.5, shape="hvh"),
            fill="tozeroy", fillcolor="rgba(8,121,109,.14)" if outcome == 0 else "rgba(173,100,42,.13)",
            customdata=counts,
            hovertemplate="%{fullData.name}<br>%{x:,.3g}<br>Share %{y:.1%} · %{customdata:,} rows<extra></extra>",
        ))
    figure.update_xaxes(title=x_title)
    figure.update_yaxes(title="Share within outcome group", tickformat=".0%")
    return figure


def heatmap(matrix: pd.DataFrame, labels: Sequence[str], *, correlation: bool = False) -> go.Figure:
    scale = [[0, "#b76349"], [.5, "#f8faf9"], [1, TEAL]] if correlation else [[0, PALE], [1, TEAL]]
    figure = go.Figure(go.Heatmap(
        z=matrix.to_numpy(), x=list(labels), y=list(labels), zmin=-1 if correlation else 0, zmax=1,
        colorscale=scale, xgap=1, ygap=1,
        hovertemplate="%{y} × %{x}<br>" + ("Correlation %{z:.3f}" if correlation else "%{z:.1%}") + "<extra></extra>",
        colorbar=dict(tickformat=".1f" if correlation else ".0%"),
    ))
    figure.update_xaxes(tickangle=-35, showgrid=False)
    figure.update_yaxes(autorange="reversed", showgrid=False)
    return figure
