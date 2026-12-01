import numpy as np
import pandas as pd
import pytest

from app.charts import comparison_bars, outcome_histogram
from app.diagnostics import error_counts, pareto_points
from app.services import report_table, threshold_view


def test_error_counts_match_published_fixed_cutoff():
    from loan_default.config import AUDIT_RUN

    path = AUDIT_RUN / "test_predictions.csv"
    if not path.is_file():
        pytest.skip("Local held-out prediction cache is unavailable")
    scores = pd.read_csv(path, usecols=["model_id", "score", "y_true"])
    reported = report_table("test_metrics").set_index("model_id")
    actual = error_counts(scores, .50, "model_id").set_index("model_id")
    for name in ("fn", "fp", "actual_positive", "actual_negative"):
        pd.testing.assert_series_equal(actual[name].sort_index(), reported[name].sort_index())


def test_error_rates_keep_undefined_class_denominators():
    rows = pd.DataFrame({"band": ["only adverse", "only other"], "y_true": [1, 0], "score": [.1, .9]})
    result = error_counts(rows, .5, "band").set_index("band")
    assert result.loc["only adverse", "false_negative_rate"] == 1
    assert result.loc["only other", "false_positive_rate"] == 1
    assert pd.isna(result.loc["only adverse", "false_positive_rate"])
    assert pd.isna(result.loc["only other", "false_negative_rate"])


def test_pareto_frontier_keeps_ties_and_tradeoffs():
    frame = pd.DataFrame({"cost": [1, 2, 2, 4], "auc": [.62, .68, .68, .66]})
    assert pareto_points(frame, "cost", "auc").tolist() == [True, True, True, False]


def test_chart_probabilities_and_outcome_normalization():
    scores = np.array([.09, .10, .5])
    rows = threshold_view(scores, .1).assign(model=["A", "B", "C"])
    fig = comparison_bars(rows, .1)
    np.testing.assert_array_equal(fig.data[0].x, scores)
    assert fig.layout.shapes[0].x0 == .1

    sample = pd.DataFrame({"score": [.4, .7, .7, .9], "target": [0, 0, 0, 1]})
    distribution = outcome_histogram(sample, "score", "Score")
    assert all(np.isclose(sum(trace.y), 1) for trace in distribution.data)
