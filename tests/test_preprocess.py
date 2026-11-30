import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from loan_default.data import load_and_prepare
from loan_default.analysis.eda import run_eda
from loan_default.preprocessing import (
    build_input_schema,
    build_preprocessor,
    infer_feature_types,
    save_input_schema,
    select_missing_indicator_cols,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_loans.csv"


class PreprocessAndEdaTest(unittest.TestCase):
    def test_unfitted_preprocessor_handles_missing_and_unseen_categories(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        train_df = prepared.splits["train"]
        val_df = prepared.splits["validation"].copy()

        # Inject an unseen category and a missing numeric in validation.
        val_df.loc[val_df.index[0], "grade"] = "UNSEEN_GRADE"
        val_df.loc[val_df.index[0], "annual_inc"] = np.nan

        num_cols, cat_cols = infer_feature_types(train_df, prepared.feature_cols)
        ind_cols = select_missing_indicator_cols(train_df, num_cols, min_missing_rate=0.0)
        self.assertIn("annual_inc", num_cols)
        self.assertIn("grade", cat_cols)

        preprocessor = build_preprocessor(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            indicator_cols=ind_cols,
            max_categories=25,
            scale_numeric=False,
        )
        X_train_t = preprocessor.fit_transform(train_df[prepared.feature_cols])
        X_val_t = preprocessor.transform(val_df[prepared.feature_cols])

        self.assertEqual(X_train_t.shape[1], X_val_t.shape[1])
        self.assertFalse(np.isnan(X_train_t).any())
        self.assertFalse(np.isnan(X_val_t).any())

        # Scaled variant for PCA + Logistic Regression comparison.
        scaled_preprocessor = build_preprocessor(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            indicator_cols=ind_cols,
            scale_numeric=True,
        )
        X_scaled = scaled_preprocessor.fit_transform(train_df[prepared.feature_cols])
        self.assertFalse(np.isnan(X_scaled).any())

    def test_schema_export_and_training_only_eda(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        train_df = prepared.splits["train"]
        num_cols, cat_cols = infer_feature_types(train_df, prepared.feature_cols)
        ind_cols = select_missing_indicator_cols(train_df, num_cols, min_missing_rate=0.0)
        schema = build_input_schema(
            train_df,
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            indicator_cols=ind_cols,
        )

        with TemporaryDirectory() as tmp:
            schema_path = Path(tmp) / "input_schema.json"
            save_input_schema(schema, schema_path)
            loaded = json.loads(schema_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["feature_names"], [*num_cols, *cat_cols])
            self.assertIn("annual_inc", loaded["numeric_features"])
            self.assertIn("grade", loaded["categorical_features"])

            eda_dir = Path(tmp) / "eda"
            summary = run_eda(train_df, eda_dir, feature_cols=prepared.feature_cols)
            self.assertEqual(summary["n_train"], len(train_df))
            for name in (
                "class_balance.png",
                "missingness_by_class.png",
                "feature_distributions.png",
                "categorical_default_rates.png",
                "missingness_summary.csv",
                "eda_summary.json",
            ):
                self.assertGreater((eda_dir / name).stat().st_size, 0)

            # EDA must reject non-training rows.
            combined = pd.concat([train_df, prepared.splits["test"]], ignore_index=True)
            with self.assertRaisesRegex(ValueError, "training rows only"):
                run_eda(combined, eda_dir, feature_cols=prepared.feature_cols)
