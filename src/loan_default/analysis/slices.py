"""Freeze borrower groups on training data and export assignments for evaluation."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import quantiles

SPLITS = {"train", "validation", "test"}
NULLS = {"", "na", "nan", "n/a", "null"}
KEY_COLUMNS = {"borrower_id", "split", "target", "y_true", "y_pred", "score", "model_id", "threshold"}


def read_borrowers(path, features):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"borrower_id", "split", *features}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        seen = set()
        for number, row in enumerate(reader, start=2):
            if any(row.get(column) is None for column in required):
                raise ValueError(f"{path.name}:{number}: incomplete row")
            borrower_id, split = row["borrower_id"].strip(), row["split"].strip()
            if not borrower_id or borrower_id in seen or split not in SPLITS:
                raise ValueError(f"{path.name}:{number}: invalid split or blank or repeated borrower ID")
            seen.add(borrower_id)
            yield borrower_id, split, row


def is_missing(value):
    return value.strip().lower() in NULLS


def income_value(value):
    if is_missing(value):
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Income must be numeric and finite, or missing")
    return number


def fit_rules(path, income, features):
    if not features or len(features) != len(set(features)) or KEY_COLUMNS.intersection(features):
        raise ValueError("Provide unique approved model input columns, excluding IDs and outcomes")
    if income not in features:
        raise ValueError("The income column must be one of the approved inputs")
    incomes = []
    train_count = 0
    for _, split, row in read_borrowers(path, features):
        if split != "train":
            raise ValueError("Fit requires a training-only export")
        train_count += 1
        value = income_value(row[income])
        if value is not None:
            incomes.append(value)
    if len(incomes) < 3:
        raise ValueError("At least three nonmissing training incomes are required")
    return {
        "income_column": income,
        "feature_columns": features,
        "income_cutpoints": quantiles(incomes, n=3, method="inclusive"),
        "missing_share_cutoff": 0.10,
        "training_rows": train_count,
        "training_incomes": len(incomes),
    }


def assign_groups(path, rules, split):
    income = rules["income_column"]
    features = rules["feature_columns"]
    lower, upper = rules["income_cutpoints"]
    groups = []
    for borrower, row_split, row in read_borrowers(path, features):
        if row_split != split:
            continue
        value = income_value(row[income])
        if value is None:
            income_group = "missing"
        elif value <= lower:
            income_group = "low"
        elif value <= upper:
            income_group = "middle"
        else:
            income_group = "high"

        missing_count = sum(is_missing(row[column]) for column in features)
        if not missing_count:
            missing_group = "none"
        elif missing_count / len(features) <= rules["missing_share_cutoff"]:
            missing_group = "up to 10%"
        else:
            missing_group = "over 10%"
        for name, group in (("income", income_group), ("missingness", missing_group)):
            groups.append((borrower, split, name, group))
    if not groups:
        raise ValueError(f"No borrower rows for {split}")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Save group rules from training rows")
    fit.add_argument("borrowers", type=Path)
    fit.add_argument("--income", required=True)
    fit.add_argument("--features", nargs="+", required=True)
    fit.add_argument("--output", type=Path, required=True)
    apply = commands.add_parser("apply", help="Apply saved rules without refitting")
    apply.add_argument("borrowers", type=Path)
    apply.add_argument("--rules", type=Path, required=True)
    apply.add_argument("--split", choices=("validation", "test"), required=True)
    apply.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "fit":
            rules = fit_rules(args.borrowers, args.income, args.features)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rules, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        else:
            rules = json.loads(args.rules.read_text(encoding="utf-8"))
            groups = assign_groups(args.borrowers, rules, args.split)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("borrower_id", "split", "slice_name", "slice_value"))
                writer.writerows(groups)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"Slice preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
