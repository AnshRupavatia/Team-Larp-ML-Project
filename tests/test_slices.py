import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from loan_default.analysis.slices import assign_groups, fit_rules


class SliceRulesTest(unittest.TestCase):
    def test_held_out_rows_use_frozen_training_boundaries(self):
        with TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.csv"
            test = Path(tmp) / "test.csv"
            train.write_text(
                "borrower_id,split,income,amount\na,train,10,5\nb,train,20,5\nc,train,30,5\n",
                encoding="utf-8",
            )
            test.write_text(
                "borrower_id,split,income,amount\nd,test,1000,5\ne,test,,5\nf,test,20,5\n",
                encoding="utf-8",
            )
            rules = fit_rules(train, "income", ["income", "amount"])
            groups = assign_groups(test, rules, "test")
            self.assertEqual(groups, [
                ("d", "test", "income", "high"), ("d", "test", "missingness", "none"),
                ("e", "test", "income", "missing"), ("e", "test", "missingness", "over 10%"),
                ("f", "test", "income", "middle"), ("f", "test", "missingness", "none"),
            ])
            with self.assertRaisesRegex(ValueError, "training-only"):
                fit_rules(test, "income", ["income", "amount"])

    def test_rejects_duplicate_borrower_ids(self):
        with TemporaryDirectory() as tmp:
            train = Path(tmp) / "train.csv"
            with train.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows([
                    ("borrower_id", "split", "income"),
                    ("a", "train", "10"),
                    ("a", "train", "20"),
                ])
            with self.assertRaisesRegex(ValueError, "repeated borrower ID"):
                fit_rules(train, "income", ["income"])
