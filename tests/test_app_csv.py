from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from streamlit.testing.v1 import AppTest

from app.app import prepare_inputs, read_uploaded_csv, score_input


class AppCsvTest(unittest.TestCase):
    def test_home_credit_upload_matches_training_cleanup_for_legacy_schema(self):
        from loan_default.data import DATASET_PROFILES, clean_sentinels

        schema = {
            "feature_names": ["AMT_INCOME_TOTAL", "DAYS_EMPLOYED", "ORGANIZATION_TYPE"],
            "numeric_features": {"AMT_INCOME_TOTAL": {}, "DAYS_EMPLOYED": {}},
            "categorical_features": {"ORGANIZATION_TYPE": {}},
        }
        raw = read_uploaded_csv(
            b"AMT_INCOME_TOTAL,DAYS_EMPLOYED,ORGANIZATION_TYPE\n100000,365243,XNA\n200000,-1000,Business\n"
        )
        profile = DATASET_PROFILES["home_credit"]
        cleaned = clean_sentinels(
            raw, extra_sentinel_strings=profile.extra_sentinel_strings,
            numeric_sentinels=profile.numeric_sentinels,
        )
        pd.testing.assert_frame_equal(prepare_inputs(raw, schema), prepare_inputs(cleaned, schema))
        raw.loc[0, "DAYS_EMPLOYED"] = "invalid"
        with self.assertRaisesRegex(ValueError, "DAYS_EMPLOYED must contain numbers"):
            prepare_inputs(raw, schema)

    def test_streamlit_upload_exposes_download_and_recovers_from_bad_csv(self):
        schema = {
            "feature_names": ["amount"],
            "numeric_features": {"amount": {"train_median": 100}},
            "categorical_features": {},
        }
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"LOAN_ARTIFACTS": tmp}):
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "input_schema.json").write_text(json.dumps(schema), encoding="utf-8")
            (root / "run_metadata.json").write_text('{"threshold": 0.5}', encoding="utf-8")
            classifier = DecisionTreeClassifier().fit(pd.DataFrame({"amount": [100.0, 900.0]}), [0, 1])
            joblib.dump(classifier, root / "models/decision_tree.joblib")
            page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "app.py")).run()
            page.file_uploader[0].set_value(("bad.csv", b"amount\n100,200\n", "text/csv")).run()
            self.assertFalse(page.exception)
            self.assertIn("same number of columns", page.error[0].value)
            self.assertEqual(len(page.get("download_button")), 1)
            page.file_uploader[0].set_value(("good.csv", b"amount\n900\n100\n", "text/csv")).run()
            self.assertFalse(page.exception or page.error)
            self.assertEqual(page.dataframe[0].value["score"].tolist(), [1.0, 0.0])
            download = page.get("download_button")[1]
            self.assertEqual(download.proto.label, "Download scores")
            self.assertTrue(download.proto.url.endswith(".csv"))

    def test_batch_round_trip(self):
        schema = {
            "feature_names": ["amount"],
            "numeric_features": {"amount": {}},
            "categorical_features": {},
        }
        pipeline = DecisionTreeClassifier().fit(pd.DataFrame({"amount": [100.0, 900.0]}), [0, 1])
        uploaded = read_uploaded_csv(b"amount\n900\n100\n")
        result = score_input(uploaded, schema, pipeline, 0.5)
        downloadable = pd.read_csv(StringIO(result.to_csv(index=False)))
        self.assertEqual(downloadable["row"].tolist(), [1, 2])
        self.assertEqual(downloadable["score"].tolist(), [1.0, 0.0])
        self.assertEqual(downloadable["flag_at_threshold"].tolist(), [True, False])

    def test_rejects_ambiguous_csv(self):
        for payload, error in (
            (b"", "CSV is empty"),
            (b"amount,amount\n100,200\n", "duplicate column"),
            (b"amount\n100,200\n", "same number of columns"),
            (b'amount\n"unclosed\n', "Invalid CSV"),
        ):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, error):
                    read_uploaded_csv(payload)
