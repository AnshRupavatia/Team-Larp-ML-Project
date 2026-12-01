import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from app.services import (
    grouped_shap, prepare_inputs, read_uploaded_csv, report_table, scores_in_batches, threshold_view, validate_fields,
    validation_cost,
)
from loan_default.config import AUDIT_MODELS


def test_batch_probability_and_threshold_boundaries():
    schema = {"feature_names": ["amount"], "numeric_features": {"amount": {}}, "categorical_features": {}}
    inputs = prepare_inputs(read_uploaded_csv(b"amount\n100\n900\n"), schema)
    model = DecisionTreeClassifier(random_state=42).fit(inputs, [0, 1])
    progress = []
    values = scores_in_batches(inputs, model, progress.append, batch_size=1)
    np.testing.assert_array_equal(values, [0, 1])
    assert progress == [0.5, 1]
    for cutoff, expected in ((0, [True, True]), (0.5, [False, True]), (1, [False, True])):
        result = threshold_view(values, cutoff)
        assert result.flag_at_threshold.tolist() == expected
        pd.testing.assert_series_equal(result.score, pd.Series(values, name="score"))


def test_input_validation_distinguishes_blank_from_invalid():
    schema = {"feature_names": ["AMT_INCOME_TOTAL"], "numeric_features": {"AMT_INCOME_TOTAL": {}},
              "categorical_features": {}}
    validate_fields(prepare_inputs(pd.DataFrame({"AMT_INCOME_TOTAL": [None, 0, 1e9]}), schema))
    with pytest.raises(ValueError, match="Annual income must be at least 0 or blank"):
        validate_fields(prepare_inputs(pd.DataFrame({"AMT_INCOME_TOTAL": [-1]}), schema))


def test_policy_uses_published_validation_grid_and_test_costs():
    grid = report_table("validation_cost_grid")
    assert validation_cost(grid, "xgboost", 10, .10) == pytest.approx(655.2222222222)
    assert validation_cost(grid, "xgboost", 10, 0) == pytest.approx(919.2777777778)
    assert validation_cost(grid, "xgboost", 10, 1) == pytest.approx(807.2222222222)
    table = report_table("policies")
    selection = table.loc[(table.model_id == "logistic_reference") & (table.ratio == 10)]
    assert len(selection) == 4
    best = selection.loc[selection.policy.eq("validation optimum")].iloc[0]
    assert best.threshold == pytest.approx(.0960730404)
    assert best.cost_per_1000 == pytest.approx(627.6666666667)


def test_performance_evidence_accounts_for_all_models():
    frame = report_table("test_metrics")
    assert set(frame.model_id) == set(AUDIT_MODELS)
    best = frame.loc[frame.roc_auc.idxmax()]
    assert best.model_id == "lightgbm"
    assert round(best.roc_auc, 4) == .6807
    assert round(best.average_precision, 4) == .1642
    assert (frame[["tn", "fp", "fn", "tp"]].sum(axis=1) == frame.n).all()


def test_grouped_shap_matches_a_single_known_probability_change():
    data = pd.DataFrame({"amount": [100.0, 900.0]})
    preprocessor = ColumnTransformer([("num", "passthrough", ["amount"])], verbose_feature_names_out=False)
    model = Pipeline([("preprocessor", preprocessor), ("classifier", DecisionTreeClassifier(random_state=42))])
    model.fit(data, [0, 1])
    attributions = grouped_shap(model, data.iloc[1:], data.iloc[:1]).set_index("feature")
    assert attributions.impact.to_dict() == {"amount": 100.0, "Other encoded inputs": 0.0}
