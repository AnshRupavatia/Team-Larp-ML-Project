import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np

from loan_default.cost_sensitive import fit_policies
from loan_default.data import export_prepared_data, load_and_prepare
from loan_default.evaluate import MODELS, load_predictions
from loan_default.models import AdaptivePCA, ModelConfig, build_all_pipelines
from loan_default.preprocessing import infer_feature_types
from loan_default.score import verify_manifest
from loan_default.train import train_and_export

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_loans.csv"


class ModelsAndTrainingTest(unittest.TestCase):
    def test_all_seven_pipelines_and_incremental_pca_fit_cleanly(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        train_df = prepared.splits["train"]
        val_df = prepared.splits["validation"]
        num_cols, cat_cols = infer_feature_types(train_df, prepared.feature_cols)

        pipelines = build_all_pipelines(
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            config=ModelConfig(seed=42, threads=1),
        )
        self.assertEqual(tuple(pipelines.keys()), MODELS)

        X_train = train_df[prepared.feature_cols]
        y_train = train_df["target"].to_numpy()
        X_val = val_df[prepared.feature_cols]

        for model_id, pipe in pipelines.items():
            pipe.fit(X_train, y_train)
            scores = pipe.predict_proba(X_val)[:, 1]
            self.assertEqual(len(scores), len(X_val), msg=model_id)
            self.assertTrue(np.all(np.isfinite(scores)), msg=model_id)
            self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)), msg=model_id)

        # Verify IncrementalPCA fallback produces valid projections and variance ratios.
        rng = np.random.default_rng(42)
        X_dense = rng.normal(size=(30, 8))
        ipca = AdaptivePCA(max_incremental_components=4, batch_size=12, force_incremental=True)
        transformed = ipca.fit_transform(X_dense)
        self.assertTrue(ipca.used_incremental_)
        self.assertEqual(transformed.shape, (30, 4))
        self.assertGreater(float(ipca.explained_variance_ratio_.sum()), 0.0)

    def test_fixture_training_exports_integrate_with_evaluate_and_ignore_test_split(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            out_dir = root / "artifacts"
            eval_dir = root / "eval"

            export_prepared_data(prepared, splits_dir)
            # Delete test_borrowers.csv to prove training runs with test rows unread.
            (splits_dir / "test_borrowers.csv").unlink()

            subprocess.run(
                [
                    sys.executable, "-m", "loan_default.train",
                    "--splits-dir", str(splits_dir),
                    "--output-dir", str(out_dir),
                    "--threads", "1",
                    "--inference-repeats", "2",
                    "--demo-model", "random_forest",
                ],
                check=True,
            )

            for model_id in MODELS:
                model_path = out_dir / "models" / f"{model_id}.joblib"
                self.assertGreater(model_path.stat().st_size, 0)

            metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["threads"], 1)
            self.assertEqual(metadata["demo_model_id"], "random_forest")
            self.assertLessEqual(metadata["demo_reload_max_abs_diff"], 1e-12)
            self.assertIsNotNone(metadata["pca_report"])
            self.assertGreater(metadata["pca_report"]["n_components"], 0)
            self.assertLessEqual(metadata["pca_report"]["cumulative_explained_variance"], 1.000001)

            # Verify saved demo pipeline loads and matches exported predictions.csv.
            demo_pipe = joblib.load(out_dir / "models" / "random_forest.joblib")
            val_df = prepared.splits["validation"]
            reloaded_scores = demo_pipe.predict_proba(val_df[prepared.feature_cols])[:, 1]
            groups = load_predictions(out_dir / "predictions.csv", "validation")
            exported_scores = np.array([
                groups["random_forest"][str(bid)][1] for bid in val_df["borrower_id"]
            ])
            self.assertTrue(np.allclose(reloaded_scores, exported_scores, atol=1e-12))

            # Verify evaluation script and cost policy consume the exports cleanly.
            subprocess.run(
                [
                    sys.executable, "-m", "loan_default.evaluate",
                    str(out_dir / "predictions.csv"),
                    "--split", "validation",
                    "--efficiency", str(out_dir / "efficiency.csv"),
                    "--output", str(eval_dir),
                ],
                check=True,
            )
            with (eval_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
                metric_rows = list(csv.DictReader(handle))
            self.assertEqual([r["model_id"] for r in metric_rows], list(MODELS))
            for fname in ("roc.png", "precision_recall.png", "score_bands.png", "efficiency.png", "efficiency_summary.csv"):
                self.assertGreater((eval_dir / fname).stat().st_size, 0)

            with (out_dir / "pca_variance.csv").open(encoding="utf-8", newline="") as handle:
                pca_rows = list(csv.DictReader(handle))
            self.assertEqual(len(pca_rows), metadata["pca_report"]["n_components"])
            self.assertAlmostEqual(
                float(pca_rows[-1]["cumulative_explained_variance"]),
                metadata["pca_report"]["cumulative_explained_variance"],
                places=6,
            )

            # Verify UI-style single-row inference with missing numeric + unseen categorical value.
            single_row = val_df[prepared.feature_cols].iloc[[0]].copy()
            single_row.iloc[0, single_row.columns.get_loc("annual_inc")] = np.nan
            single_row.iloc[0, single_row.columns.get_loc("grade")] = "UNSEEN_GRADE"
            for model_id in MODELS:
                loaded_pipe = joblib.load(out_dir / "models" / f"{model_id}.joblib")
                score = float(loaded_pipe.predict_proba(single_row)[0, 1])
                self.assertTrue(np.isfinite(score) and 0.0 <= score <= 1.0, msg=model_id)

            policies = fit_policies(groups)
            self.assertIn(policies["model_id"], MODELS)

    def test_frozen_models_score_held_out_split_for_evaluate(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            out_dir = root / "artifacts"
            test_eval_dir = root / "test_eval"

            export_prepared_data(prepared, splits_dir)
            train_and_export(
                train_df=prepared.splits["train"],
                val_df=prepared.splits["validation"],
                feature_cols=prepared.feature_cols,
                output_dir=out_dir,
                inference_repeats=2,
            )
            test_preds = out_dir / "test_predictions.csv"
            subprocess.run(
                [
                    sys.executable, "-m", "loan_default.score",
                    str(splits_dir / "test_borrowers.csv"),
                    "--models-dir", str(out_dir / "models"),
                    "--metadata", str(out_dir / "run_metadata.json"),
                    "--manifest", str(splits_dir / "split_manifest.csv"),
                    "--split", "test",
                    "--output", str(test_preds),
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable, "-m", "loan_default.evaluate",
                    str(test_preds),
                    "--split", "test",
                    "--efficiency", str(out_dir / "efficiency.csv"),
                    "--output", str(test_eval_dir),
                ],
                check=True,
            )
            self.assertGreater((test_eval_dir / "metrics.csv").stat().st_size, 0)

    def test_manifest_rejects_rows_from_a_different_split(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", min_borrowers=50)
        with self.assertRaisesRegex(ValueError, "do not match"):
            verify_manifest(prepared.splits["validation"], prepared.manifest, "test")

    def test_train_and_export_rejects_overlapping_splits(self):
        prepared = load_and_prepare(FIXTURE_PATH, profile_name="lendingclub", seed=42, min_borrowers=50)
        train_df = prepared.splits["train"]
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "disjoint"):
                train_and_export(train_df, train_df, prepared.feature_cols, Path(tmp))
