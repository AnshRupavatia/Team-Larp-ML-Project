import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from loan_default.evaluate import MODELS, load_predictions, write_csv


def fixture_rows():
    return [
        {"model_id": model, "split": "validation", "borrower_id": str(index),
         "y_true": actual, "score": score, "threshold": 0.5, "y_pred": int(score >= 0.5)}
        for model in MODELS
        for index, (actual, score) in enumerate([(0, 0.1), (0, 0.6), (1, 0.4), (1, 0.9)])
    ]


class EvaluationSmokeTest(unittest.TestCase):
    def test_cli_accepts_aligned_exports(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            predictions = folder / "predictions.csv"
            slices = folder / "slices.csv"
            timings = folder / "efficiency.csv"
            output = folder / "results"
            write_csv(predictions, fixture_rows())
            write_csv(slices, [
                {"borrower_id": str(index), "split": "validation",
                 "slice_name": "income", "slice_value": band}
                for index, band in enumerate(["low", "high", "low", "high"])
            ])
            write_csv(timings, [
                {"model_id": model, "fit_seconds": index + 1, "inference_ms_per_1000": 2,
                 "model_size_mib": 0.02, "machine": "fixture", "threads": 1}
                for index, model in enumerate(MODELS)
            ])
            subprocess.run([
                sys.executable, "-m", "loan_default.evaluate", str(predictions), "--split", "validation",
                "--slices", str(slices), "--efficiency", str(timings), "--output", str(output),
            ], check=True)
            with (output / "metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["model_id"] for row in rows], list(MODELS))
            self.assertAlmostEqual(float(rows[0]["roc_auc"]), 0.75)
            self.assertAlmostEqual(float(rows[0]["average_precision"]), 5 / 6)
            self.assertEqual([rows[0][name] for name in ("tn", "fp", "fn", "tp")], ["1"] * 4)
            for name in ("roc.png", "precision_recall.png", "score_bands.png",
                         "efficiency.png", "efficiency_summary.csv", "slice_errors.csv"):
                self.assertGreater((output / name).stat().st_size, 0)

    def test_rejects_misaligned_borrowers(self):
        with TemporaryDirectory() as tmp:
            predictions = Path(tmp) / "predictions.csv"
            rows = fixture_rows()
            rows[-1]["borrower_id"] = "different-borrower"
            write_csv(predictions, rows)
            with self.assertRaisesRegex(ValueError, "borrower IDs or actual labels differ"):
                load_predictions(predictions, "validation")
