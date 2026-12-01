"""Shared presentation and the single and batch scoring workspaces."""

from base64 import b64encode
from hashlib import sha256
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.services import (
    DISPLAY_NAMES, EVIDENCE, FIELD_RULES, artifact, demo_row, local_explanation, pipeline_for, prepare_inputs,
    read_uploaded_csv, report_table, scores_in_batches, threshold_view, validate_fields, validation_cost,
)

ASSETS = Path(__file__).parent / "assets"
TEAL, INK, MUTED = "#08796d", "#172f31", "#526969"
RISK = {"Low": "#146245", "Medium": "#845311", "High": "#a2323d"}
TRIAGE_HELP = "Scores below the cutoff pass the screen. Flagged scores enter review. Scores at least 10 percentage points above the cutoff, capped at 100%, show a high-risk decline suggestion."


def init_theme() -> None:
    st.html(ASSETS / "style.css")


def wordmark() -> None:
    logo = b64encode((ASSETS / "risklens.svg").read_bytes()).decode("ascii")
    st.html(f'<div class="rl-brand"><img src="data:image/svg+xml;base64,{logo}" alt="">RiskLens</div>')


def footer() -> None:
    st.html('<div class="rl-footer"><span>Team Larp · Machine learning course project · v1.0</span>'
            '<span>Educational use only. Never use these scores for real lending decisions.</span></div>')


def heading(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def published_figure(name: str, caption: str) -> None:
    path = EVIDENCE / "figures" / name
    if path.is_file():
        st.image(str(path), caption=caption)
    else:
        st.info(f"{caption} are unavailable in this checkout.")


def chart(fig, height: int = 280) -> None:
    styled = (
        fig.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED, titleColor=INK, gridColor="#e6efec", domainColor="#b5ccca",
            labelFont="sans-serif", titleFont="sans-serif", titlePadding=10,
        )
        .configure_legend(orient="bottom", labelColor=INK, titleColor=INK, labelFont="sans-serif")
    )
    st.altair_chart(styled, width="stretch", theme=None)


def cards(values: list[tuple[str, str, str]], style: str = "kpis") -> None:
    content = "".join(
        f'<div class="rl-card"><div class="rl-kicker">{escape(label)}</div>'
        f'<div class="rl-value">{escape(value)}</div><p>{escape(caption)}</p></div>'
        for label, value, caption in values
    )
    st.html(f'<div class="rl-{style}">{content}</div>')


def overview(summary: dict) -> None:
    best = report_table("test_metrics").sort_values("roc_auc", ascending=False).iloc[0]
    st.html("""
        <section class="rl-hero">
          <div class="rl-kicker">RiskLens · Credit analytics</div>
          <h1>Credit risk workspace</h1>
          <p>Score applications for payment difficulty, compare fitted models, and explore how screening thresholds change decisions.</p>
        </section>
    """)
    cards([
        ("Top held-out model", DISPLAY_NAMES[best.model_id], "Highest test ROC AUC"),
        ("Held-out ROC AUC", f"{best.roc_auc:.4f}", "Ranking across score thresholds"),
        ("Applications", f"{summary['retained_borrowers']:,}", "Stratified modelling cohort"),
        ("Source predictors", str(summary["retained_feature_count"]), "Retained after the timing review"),
    ])
    st.subheader("How it works")
    cards([
        ("Enter details", "Prepare a case", "Start with representative values or upload a CSV."),
        ("Run a model", "Score the risk", "Score payment difficulty with a saved pipeline."),
        ("Read the result", "Review the flag", "Check the threshold, explanation, and model agreement."),
    ], "flow")
    st.caption(f"Model selection on validation: {DISPLAY_NAMES[summary['selected_model']]}. "
               "The held-out leader above is determined separately.")


def remember(key: str, field: str) -> None:
    st.session_state.form_values[field] = st.session_state[key]


def reset_form(defaults: dict) -> None:
    st.session_state["form_values"] = defaults.copy()
    for field, value in defaults.items():
        st.session_state[f"assessment_{field}"] = value
    for key in ("assessment_input", "assessment_scores", "assessment_explanations", "assessment_request", "assessment_source"):
        st.session_state.pop(key, None)


def request_assessment(sample: pd.DataFrame, use_example: bool) -> None:
    row = sample.copy()
    if not use_example:
        for name, value in st.session_state.form_values.items():
            row[name] = st.session_state.get(f"assessment_{name}", value)
    st.session_state["assessment_request"] = (row, "Example defaults" if use_example else "Entered features")


def assessment_form(schema: dict, sample: pd.DataFrame) -> None:
    active = {key: spec for key, spec in FIELD_RULES.items() if key in sample}
    defaults = {name: None if pd.isna(sample.at[0, name]) else sample.at[0, name] for name in active}
    st.session_state.setdefault("form_values", defaults.copy())
    for group in ("Loan details", "Borrower profile", "Credit history"):
        with st.container(border=True):
            st.markdown(f"**{group}**")
            columns = st.columns(2)
            fields = [(name, spec) for name, spec in active.items() if spec[0] == group]
            for index, (name, (_, label, lower, upper, help_text)) in enumerate(fields):
                column = columns[index % 2]
                key = f"assessment_{name}"
                if key not in st.session_state:
                    value = st.session_state.form_values[name]
                    st.session_state[key] = float(value) if name in schema["numeric_features"] and value is not None else value
                if name in schema["categorical_features"]:
                    column.selectbox(label, [*schema["categorical_features"][name]["allowed_categories"], None],
                                     key=key, help=help_text, format_func=lambda choice: choice or "(missing)",
                                     on_change=remember, args=(key, name))
                else:
                    column.number_input(label, min_value=lower, max_value=upper, value=None, step=1.0,
                                        key=key, help=help_text, on_change=remember, args=(key, name))
    st.caption("Other inputs use the downloadable example. Loan amounts were excluded during the timing review.")
    left, middle, right = st.columns([1.2, 1, 1])
    left.button("Assess risk", type="primary", width="stretch", on_click=request_assessment, args=(sample, False))
    middle.button("Score example", width="stretch", on_click=request_assessment, args=(sample, True))
    right.button("Reset form", on_click=reset_form, args=(defaults,), width="stretch")


def signed_chart(frame: pd.DataFrame, label: str) -> None:
    rising = frame.loc[frame.impact.gt(0)].nlargest(3, "impact")
    falling = frame.loc[frame.impact.lt(0)].nsmallest(3, "impact")
    showing = pd.concat([rising, falling]).sort_values("impact")
    if showing.empty:
        st.info("The entered values match the comparison baseline for this explanation.")
        return
    chart(
        alt.Chart(showing).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("impact:Q", title=label),
            y=alt.Y("feature:N", sort=showing.feature.tolist(), title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.condition(alt.datum.impact > 0, alt.value(RISK["High"]), alt.value(TEAL)),
            tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("impact:Q", format="+.4f")],
        ),
        height=195,
    )
    for part, title in ((rising, "Increases the score"), (falling, "Decreases the score")):
        if not part.empty:
            st.caption(f"{title} · {', '.join(part.feature)}")


def assessment(run: Path, schema: dict, model: str, cutoff: float, ratio: int, models: list[str]) -> None:
    from loan_default.models import positive_scores

    heading("Risk assessment", "Score one application and inspect the factors behind the model output.")
    with st.spinner("Loading the selected model…"):
        pipeline = pipeline_for(run, model)
    left, right = st.columns([1.2, 1], gap="large")
    sample = demo_row(schema)
    with left:
        assessment_form(schema, sample)
        request = st.session_state.get("assessment_request")
        if request is not None:
            raw, source = request
            st.session_state.pop("assessment_input", None)
            try:
                inputs = prepare_inputs(raw, schema)
                validate_fields(inputs)
                st.session_state.update(assessment_input=inputs, assessment_scores={}, assessment_explanations={},
                                        assessment_source=source)
                st.session_state.pop("assessment_request", None)
            except (ValueError, TypeError) as exc:
                st.session_state.pop("assessment_request", None)
                st.error(str(exc))
    with right:
        with st.container(border=True):
            st.subheader("Screening result")
            inputs = st.session_state.get("assessment_input")
            if inputs is None:
                st.info("Enter application details or score the example to see the result.")
            else:
                try:
                    scores = st.session_state.assessment_scores
                    if model not in scores:
                        with st.spinner("Scoring application…"):
                            scores[model] = positive_scores(pipeline, inputs)[0]
                    result = threshold_view(np.array([scores[model]]), cutoff)
                    score, level, recommendation = result.loc[0, ["score", "risk_category", "decision"]]
                    st.metric("Estimated payment-difficulty probability", f"{score:.2%}", border=False)
                    st.progress(float(score))
                    st.html(f'<span class="rl-pill {level.lower()}">{level} risk</span>')
                    st.markdown(f"**{recommendation}**")
                    st.caption(f"Input source · {st.session_state.get('assessment_source', 'Submitted application')}")
                    st.caption(f"{DISPLAY_NAMES[model]} assigned {score:.2%} against a {cutoff:.2%} cutoff. {TRIAGE_HELP}")
                    st.download_button("Download scores", lambda: result.to_csv(index=False), "scores.csv", "text/csv", on_click="ignore")
                except (OSError, ValueError, TypeError) as exc:
                    st.error(f"Unable to score this application. {exc}")
                    return
        grid = artifact(run / "validation_cost_grid.csv")
        st.metric("Validation cost per 1,000 applications",
                  f"{validation_cost(grid, model, ratio, cutoff):,.1f} units", border=True)
        if inputs is None:
            return
    with st.expander("Why this prediction?"):
        if st.checkbox("Explain the submitted application", key="local_explain", persist_state="session"):
            cache = st.session_state.assessment_explanations
            try:
                if model not in cache:
                    with st.spinner("Preparing explanation…"):
                        cache[model] = local_explanation(inputs, prepare_inputs(sample, schema), pipeline, model)
                signed_chart(*cache[model])
            except (OSError, ValueError, TypeError) as exc:
                st.error(f"Unable to explain this score. {exc}")
    if st.checkbox("Compare all models on this application", key="local_compare", persist_state="session"):
        compare_application(run, inputs, models, cutoff, scores)


def compare_application(run: Path, inputs: pd.DataFrame, models: list[str], cutoff: float, scores: dict) -> None:
    from app.charts import comparison_bars, plot
    from loan_default.models import positive_scores

    with st.spinner("Scoring across the saved models…"):
        try:
            for name in models:
                if name not in scores:
                    scores[name] = positive_scores(pipeline_for(run, name), inputs)[0]
        except (OSError, ValueError, TypeError) as exc:
            st.error(f"Unable to compare the complete run. {exc}")
            return
    st.subheader("Model comparison")
    compare = threshold_view(np.array([scores[name] for name in models]), cutoff)
    compare.insert(0, "model", [DISPLAY_NAMES[name] for name in models])
    plot(comparison_bars(compare, cutoff), key="application-comparison", height=390)
    decision_table(compare.drop(columns="row"))


def decision_table(frame: pd.DataFrame) -> None:
    def badge(value):
        return f"color: {RISK[value]}; font-weight: 650"

    styled = frame.style.map(badge, subset=["risk_category"])
    st.dataframe(styled, hide_index=True, column_config={
        "row": "Row", "model": "Model", "score": st.column_config.NumberColumn("Probability", format="percent"),
        "flag_at_threshold": "Flagged", "decision": "Recommendation", "risk_category": "Risk tier",
    })


def retain_upload(key: str) -> None:
    uploaded = st.session_state.get(key)
    st.session_state["batch_file"] = (uploaded.name, uploaded.getvalue()) if uploaded is not None else None


def clear_batch() -> None:
    for name in ("batch_file", "batch_ident", "batch_scores", "batch_first", "batch_comparison", "batch_explanations"):
        st.session_state.pop(name, None)
    st.session_state["batch_version"] = st.session_state.get("batch_version", 0) + 1


def batch_scoring(run: Path, schema: dict, model: str, cutoff: float, models: list[str]) -> None:
    heading("Batch scoring", "Upload a schema-aligned CSV to score multiple applications and download the results.")
    with st.container(border=True):
        a, b = st.columns([2, 1])
        upload_key = f"batch_upload_{st.session_state.get('batch_version', 0)}"
        a.file_uploader("Borrower input CSV", type="csv", key=upload_key, on_change=retain_upload, args=(upload_key,))
        b.download_button("Download example CSV", demo_row(schema).to_csv(index=False), "example.csv", "text/csv",
                          on_click="ignore", width="stretch")
        b.caption(f"The example provides all {len(schema['feature_names'])} required headers. You can leave unknown values blank.")
    upload = st.session_state.get("batch_file")
    if upload is None:
        st.info("Upload a CSV to start. Use example or anonymized application data.")
        return
    filename, payload = upload
    left, right = st.columns([3, 1])
    left.caption(f"Selected file · {filename}")
    right.button("Clear batch", on_click=clear_batch)
    try:
        ident = (model, sha256(payload).hexdigest())
        if st.session_state.get("batch_ident") != ident:
            bar = st.progress(0, "Validating applications…")
            try:
                inputs = prepare_inputs(read_uploaded_csv(payload), schema)
                validate_fields(inputs)
                bar.progress(0, "Scoring applications…")
                values = scores_in_batches(inputs, pipeline_for(run, model), bar.progress)
            finally:
                bar.empty()
            st.session_state.update(batch_ident=ident, batch_scores=values, batch_first=inputs.iloc[:1].copy(),
                                    batch_comparison={model: values[0]}, batch_explanations={})
        result = threshold_view(st.session_state.batch_scores, cutoff)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Could not score this CSV. {exc}")
        return
    st.success(f"Scored {len(result):,} application rows")
    cards([
        ("Applications scored", f"{len(result):,}", DISPLAY_NAMES[model]),
        ("Flagged", f"{result.flag_at_threshold.sum():,}", f"Threshold {cutoff:.2%}"),
        ("Average score", f"{result.score.mean():.2%}", "Raw model probability"),
        ("High risk", f"{result.risk_category.eq('High').sum():,}", "Illustrative triage tier"),
    ])
    st.subheader("Risk distribution")
    distribution = result.risk_category.value_counts().rename_axis("tier").reindex(RISK, fill_value=0).reset_index(name="count")
    chart(alt.Chart(distribution).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("count:Q", title="Applications", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("tier:N", sort=list(RISK), title=None),
        color=alt.Color("tier:N", scale=alt.Scale(domain=list(RISK), range=list(RISK.values())), legend=None),
        tooltip=["tier:N", "count:Q"],
    ), height=125)
    st.subheader("Scored applications")
    decision_table(result.head(250))
    if len(result) > 250:
        st.caption("Preview shows the first 250 rows. The download includes every scored row.")
    st.caption(TRIAGE_HELP)
    st.download_button("Download results (CSV)", lambda: result.to_csv(index=False), "scores.csv", "text/csv",
                       on_click="ignore", type="primary")
    st.subheader("Inspect the first application")
    inputs = st.session_state.batch_first
    if st.checkbox("Compare the first row across models", key="batch_compare", persist_state="session"):
        compare_application(run, inputs, models, cutoff, st.session_state.batch_comparison)
    if st.checkbox("Explain the first row", key="batch_explain", persist_state="session"):
        cache = st.session_state.batch_explanations
        if model not in cache:
            with st.spinner("Preparing explanation…"):
                cache[model] = local_explanation(inputs, prepare_inputs(demo_row(schema), schema),
                                                 pipeline_for(run, model), model)
        signed_chart(*cache[model])
