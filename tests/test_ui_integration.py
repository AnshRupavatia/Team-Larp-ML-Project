"""Release checks for the published evidence and the locally frozen pipelines."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from app.services import artifact, pipeline_for, read_uploaded_csv, report_table, run_schema, score_input
from loan_default.config import AUDIT_MODELS, AUDIT_RUN, AUDIT_SPLITS, PROJECT_ROOT
from loan_default.score import score_saved_models


def test_pipeline_loader_rejects_changed_feature_order(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    inputs = pd.DataFrame({"amount": [100, 200], "term": [12, 24]})
    model = DecisionTreeClassifier(random_state=42).fit(inputs, [0, 1])
    joblib.dump(model, model_dir / "decision_tree.joblib")
    (tmp_path / "input_schema.json").write_text(json.dumps({"feature_names": ["term", "amount"]}), encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(json.dumps({"feature_cols": ["term", "amount"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="input schema is out of order"):
        pipeline_for(tmp_path, "decision_tree")


def test_published_headlines_match_the_final_report():
    summary = artifact(PROJECT_ROOT / "results/audited/tables/run_summary.json")
    metrics = report_table("test_metrics")
    best = metrics.loc[metrics.roc_auc.idxmax()]
    choice = summary["selected_model"]
    validation = report_table("validation_metrics").set_index("model_id")
    policies = report_table("policies")
    best_policy = policies.loc[(policies.model_id == choice) & (policies.ratio == 10)
                               & policies.policy.eq("validation optimum")].iloc[0]
    report = (PROJECT_ROOT / "docs/report/REPORT.md").read_text(encoding="utf-8")
    headlines = (f"{summary['retained_borrowers']:,}", str(summary["retained_feature_count"]),
                 f"{best.roc_auc:.4f}", f"{best.average_precision:.4f}", f"{validation.at[choice, 'roc_auc']:.4f}",
                 f"{best_policy.threshold:.4f}", f"{best_policy.cost_per_1000:.2f}")
    assert best.model_id == "lightgbm" and choice == "logistic_reference"
    assert all(value in report for value in headlines)


def test_five_holdout_rows_match_source_scorer_across_nine_models(tmp_path):
    split_path = AUDIT_SPLITS / "test_borrowers.csv"
    schema_path = AUDIT_RUN / "input_schema.json"
    if not split_path.is_file() or not schema_path.is_file():
        pytest.skip("Local audited split and model bundle are needed")
    metadata = artifact(AUDIT_RUN / "run_metadata.json")
    schema = run_schema(AUDIT_RUN, metadata)
    columns = schema["feature_names"]
    assert columns == metadata["feature_cols"]
    assert set(columns) == set(artifact(schema_path)["feature_names"])
    assert len(columns) == len(set(columns)) == 114
    assert set(schema["numeric_features"]) | set(schema["categorical_features"]) == set(columns)
    assert not set(schema["numeric_features"]).intersection(schema["categorical_features"])
    split = pd.read_csv(split_path, usecols=["target", *columns])
    fixed = split.iloc[[0, 17, 233, 1001, 17999]].copy()
    fixed["borrower_id"] = [f"qa-case-{number}" for number in range(1, 6)]
    reference = pd.DataFrame(score_saved_models(
        fixed, AUDIT_RUN / "models", tmp_path / "reference.csv", "test",
        threshold=float(metadata["threshold"]), feature_cols=columns, model_ids=AUDIT_MODELS,
    ))
    upload = read_uploaded_csv(fixed[columns].to_csv(index=False).encode("utf-8"))
    for name in AUDIT_MODELS:
        pipe = pipeline_for(AUDIT_RUN, name)
        assert list(pipe.feature_names_in_) == columns
        actual = score_input(upload, schema, pipe, float(metadata["threshold"]))
        expected = reference.loc[reference.model_id.eq(name)]
        np.testing.assert_allclose(actual.score, expected.score, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(actual.flag_at_threshold, expected.y_pred.astype(bool))
        print(f"{name}: 5 cases, max absolute score delta {np.max(np.abs(actual.score.to_numpy() - expected.score.to_numpy())):.3g}")
