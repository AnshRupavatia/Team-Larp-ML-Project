import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from loan_default.data import DATASET_PROFILES, HOME_CREDIT_TIMING_UNCERTAIN, export_prepared_data, load_and_prepare, select_model_features
from loan_default.analysis.slices import assign_groups, fit_rules

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_loans.csv"


class DataPipelineTest(unittest.TestCase):
    def test_home_credit_excludes_unverified_decision_time_features(self):
        data = pd.DataFrame({
            "AMT_INCOME_TOTAL": [100000],
            **{column: [1] for column in HOME_CREDIT_TIMING_UNCERTAIN},
        })
        features, decisions = select_model_features(data, DATASET_PROFILES["home_credit"])
        self.assertEqual(features, ["AMT_INCOME_TOTAL"])
        self.assertEqual(
            {row["column_name"] for row in decisions if row["decision"] == "drop"},
            HOME_CREDIT_TIMING_UNCERTAIN,
        )

    def test_fixture_cohort_deduplication_leakage_and_split_invariants(self):
        prepared = load_and_prepare(
            FIXTURE_PATH,
            profile_name="lendingclub",
            max_rows=120_000,
            seed=42,
            min_borrowers=50,
        )
        audit = prepared.audit
        self.assertEqual(audit.excluded_missing_borrower_id, 2)
        self.assertEqual(audit.excluded_repeated_borrowers, 3)
        self.assertEqual(audit.excluded_unresolved_outcome, 2)
        self.assertEqual(audit.eligible_distinct_borrowers, 58)
        self.assertEqual(audit.retained_borrowers, 58)

        # Verify label-independent earliest-origination deduplication:
        # B001 -> 2017-01-01 (Charged Off = 1); B002 -> 2016-05-01 (Fully Paid = 0);
        # B003 -> 2017-03-01 (Current -> excluded).
        manifest = prepared.manifest.set_index("borrower_id")
        self.assertEqual(int(manifest.loc["B001", "target"]), 1)
        self.assertEqual(int(manifest.loc["B002", "target"]), 0)
        self.assertNotIn("B003", manifest.index)
        self.assertNotIn("B004", manifest.index)

        # Verify leakage, ID, and outcome fields are absent from model features.
        for forbidden in ("member_id", "loan_status", "issue_d", "total_pymnt", "recoveries", "borrower_id", "target"):
            self.assertNotIn(forbidden, prepared.feature_cols)

        # Verify disjoint borrower IDs and both classes in every split.
        split_ids = {}
        for split_name, part in prepared.splits.items():
            ids = set(part["borrower_id"])
            self.assertEqual(len(ids), len(part))
            self.assertEqual(set(part["target"].unique()), {0, 1})
            split_ids[split_name] = ids

        self.assertFalse(split_ids["train"] & split_ids["validation"])
        self.assertFalse(split_ids["train"] & split_ids["test"])
        self.assertFalse(split_ids["validation"] & split_ids["test"])

        # Reproducibility with same seed.
        second = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        pd.testing.assert_frame_equal(prepared.manifest, second.manifest)

    def test_exports_integrate_with_slices_and_audit_outputs(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "artifacts"
            features_out = Path(tmp) / "reports" / "feature_decisions.csv"
            audit_out = Path(tmp) / "reports" / "data_audit.md"
            export_prepared_data(prepared, out, features_out=features_out, audit_out=audit_out)

            for fname in (
                "split_manifest.csv",
                "train_borrowers.csv",
                "validation_borrowers.csv",
                "test_borrowers.csv",
                "audit_summary.json",
            ):
                self.assertGreater((out / fname).stat().st_size, 0)

            self.assertGreater(features_out.stat().st_size, 0)
            self.assertIn("Eligible distinct borrowers", audit_out.read_text(encoding="utf-8"))

            with features_out.open(encoding="utf-8", newline="") as handle:
                decisions = {row["column_name"]: row["decision"] for row in csv.DictReader(handle)}
            self.assertEqual(decisions["total_pymnt"], "drop")
            self.assertEqual(decisions["recoveries"], "drop")
            self.assertEqual(decisions["annual_inc"], "keep")

            # Verify compatibility with loan_default.analysis.slices.fit_rules and assign_groups.
            rules = fit_rules(out / "train_borrowers.csv", prepared.income_col, prepared.feature_cols)
            val_groups = assign_groups(out / "validation_borrowers.csv", rules, "validation")
            test_groups = assign_groups(out / "test_borrowers.csv", rules, "test")
            self.assertEqual(len(val_groups), 2 * len(prepared.splits["validation"]))
            self.assertEqual(len(test_groups), 2 * len(prepared.splits["test"]))

    def test_enforces_minimum_borrower_threshold(self):
        with self.assertRaisesRegex(ValueError, "below required minimum"):
            load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", min_borrowers=100_000)
        with self.assertRaisesRegex(ValueError, "Sample size"):
            load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", min_borrowers=50, max_rows=49)
        with self.assertRaisesRegex(ValueError, "Retained predictor count"):
            load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", min_features=50)
