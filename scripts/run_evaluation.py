"""Run the existing evaluation CLIs in validation-then-test order."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from loan_default.config import (
    DATASET_PROFILES, DEFAULT_SPLITS_DIR, DEFAULT_TRAIN_RUN, MODELS_SUBDIR, RUN_METADATA_FILE,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=DATASET_PROFILES, default="home_credit")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--run", type=Path, default=DEFAULT_TRAIN_RUN)
    args = parser.parse_args()
    splits, run = args.splits, args.run
    meta = run / RUN_METADATA_FILE
    features = json.loads(meta.read_text(encoding="utf-8"))["feature_cols"]
    rules = run / "slice_rules.json"
    cost = run / "cost_rules.json"
    predictions = run / "predictions.csv"
    test_predictions = run / "test_predictions.csv"

    def call(module, *parameters):
        subprocess.run([sys.executable, "-m", f"loan_default.{module}", *map(str, parameters)], check=True)

    call("analysis.slices", "fit", splits / "train_borrowers.csv",
         "--income", DATASET_PROFILES[args.profile].income_col, "--features", *features, "--output", rules)

    def evaluate(split, prediction_file):
        assigned = run / f"{split}_slices.csv"
        call("analysis.slices", "apply", splits / f"{split}_borrowers.csv", "--rules", rules,
             "--split", split, "--output", assigned)
        call("evaluate", prediction_file, "--split", split, "--slices", assigned,
             "--efficiency", run / "efficiency.csv", "--output", run / split)

    evaluate("validation", predictions)
    call("cost_sensitive", "fit", predictions, "--output", cost)
    call("score", splits / "test_borrowers.csv", "--models-dir", run / MODELS_SUBDIR,
         "--metadata", meta, "--manifest", splits / "split_manifest.csv", "--split", "test",
         "--output", test_predictions)
    evaluate("test", test_predictions)
    call("cost_sensitive", "compare", test_predictions, "--rules", cost,
         "--output", run / "test_policy_costs.csv")


if __name__ == "__main__":
    main()
