import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.app import demo_row, prepare_inputs
from loan_default.config import DEFAULT_DEMO_RUN, INPUT_SCHEMA_FILE, PROJECT_ROOT
from loan_default.models import AdaptivePCA, positive_scores
from src.models import AdaptivePCA as LegacyAdaptivePCA


def test_config_and_legacy_import():
    assert PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert DEFAULT_DEMO_RUN == PROJECT_ROOT / "models" / "primary"
    assert (PROJECT_ROOT / "app" / "app.py").is_file()
    assert LegacyAdaptivePCA is AdaptivePCA


def test_original_saved_pca_scores_example():
    artifact = DEFAULT_DEMO_RUN / "models" / "pca_logistic.joblib"
    if not artifact.is_file():
        pytest.skip("The original fitted PCA model is local and ignored")
    schema = json.loads((DEFAULT_DEMO_RUN / INPUT_SCHEMA_FILE).read_text(encoding="utf-8"))
    example = prepare_inputs(demo_row(schema), schema)
    scores = positive_scores(joblib.load(artifact), example)
    assert scores.shape == (1,)
    assert np.isfinite(scores).all()
