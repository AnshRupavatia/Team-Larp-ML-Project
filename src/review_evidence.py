"""Reproduce the Home Credit timing sensitivity and aggregate error review."""

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
from src.evaluate import load_predictions, write_csv


def timing_comparison(primary_run, retrospective_run):
    rows = []
    for name, run in (("pre-decision", primary_run), ("retrospective snapshot", retrospective_run)):
        metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
        for split in ("validation", "test"):
            with (run / split / "metrics.csv").open(encoding="utf-8", newline="") as handle:
                rows.extend(
                    {"feature_set": name, "features": metadata["feature_count"], **row}
                    for row in csv.DictReader(handle)
                )
    return rows


def error_review(root, run):
    cutoff = json.loads((run / "cost_rules.json").read_text(encoding="utf-8"))
    model = cutoff["model_id"]
    scores = load_predictions(run / "test_predictions.csv", "test")[model]
    columns = ["borrower_id", "target", "DAYS_BIRTH", "DAYS_EMPLOYED", "AMT_INCOME_TOTAL"]
    cases = pd.read_csv(root / "splits/test_borrowers.csv", usecols=columns, dtype={"borrower_id": str})
    aligned = [scores[key] for key in cases["borrower_id"]]
    if len(cases) != len(scores) or any(row[0] != label for row, label in zip(aligned, cases["target"])):
        raise ValueError("Test predictions do not match exported rows or labels")
    cases = cases.assign(score=[row[1] for row in aligned])
    rows = []
    adverse = cases[cases["target"] == 1]
    for policy, threshold in (("fixed 0.50", 0.50), ("validation 10:1", cutoff["thresholds"]["10"])):
        caught = adverse["score"] >= threshold if threshold is not None else pd.Series(False, index=adverse.index)
        for name, group in (("caught", adverse[caught]), ("missed", adverse[~caught])):
            row = {"model_id": model, "policy": policy, "threshold": threshold,
                   "adverse_outcome_group": name, "n": len(group)}
            for column in ("score", *columns[2:]):
                observed = group[column].dropna()
                row[f"{column}_observed"] = len(observed)
                row[f"{column}_median"] = observed.median() if len(observed) else None
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run root containing splits/ and run/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--retrospective-run", type=Path, help="Optional original 120-feature run for comparison")
    args = parser.parse_args()
    run = args.root / "run"
    errors = error_review(args.root, run)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.retrospective_run:
        write_csv(args.output / "timing_sensitivity.csv", timing_comparison(run, args.retrospective_run))
    write_csv(args.output / "adverse_case_comparison.csv", errors)


if __name__ == "__main__":
    main()
