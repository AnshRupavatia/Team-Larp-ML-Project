"""Evaluate the shared prediction export and write aggregate course figures."""

import argparse
from pathlib import Path

from loan_default.analysis.efficiency import efficiency_plot
from loan_default.analysis.errors import slice_metrics
from loan_default.analysis.visualization import score_plots
from loan_default.config import AUDIT_MODELS, METRICS_FILE, MODELS
from loan_default.utils import read_rows, write_csv

PREDICTION_FIELDS = {
    "model_id", "split", "borrower_id", "y_true", "score", "threshold", "y_pred",
}


def load_predictions(path, split):
    groups = {}
    for line, row in read_rows(path, PREDICTION_FIELDS):
        if row["split"] != split:
            continue
        model = row["model_id"]
        borrower = row["borrower_id"].strip()
        try:
            actual, predicted = int(row["y_true"]), int(row["y_pred"])
            score, threshold = float(row["score"]), float(row["threshold"])
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line}: invalid prediction values") from exc
        if (not borrower or actual not in (0, 1)
                or not 0 <= score <= 1 or not 0 <= threshold <= 1
                or predicted != int(score >= threshold)):
            raise ValueError(f"{path.name}:{line}: invalid ID, label, score or threshold")
        records = groups.setdefault(model, {})
        if borrower in records:
            raise ValueError(f"{model}: duplicate borrower within {split}")
        records[borrower] = actual, score, threshold, predicted

    expected = AUDIT_MODELS if set(groups).intersection(set(AUDIT_MODELS) - set(MODELS)) else MODELS
    if groups.keys() != set(expected):
        missing = sorted(set(expected) - groups.keys())
        extra = sorted(groups.keys() - set(expected))
        raise ValueError(f"{split}: model coverage mismatch (missing {missing}; extra {extra})")
    reference = groups[MODELS[0]]
    if {record[0] for record in reference.values()} != {0, 1}:
        raise ValueError(f"{split} must contain both outcome classes")
    for model, records in groups.items():
        if records.keys() != reference.keys() or any(
            record[0] != reference[key][0] for key, record in records.items()
        ):
            raise ValueError(f"{model}: borrower IDs or actual labels differ across models")
        if len({record[2] for record in records.values()}) != 1:
            raise ValueError(f"{model}: threshold varies within the split")
    if len({next(iter(records.values()))[2] for records in groups.values()}) != 1:
        raise ValueError("Models must use the same benchmark threshold")
    return {model: groups[model] for model in expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slices", type=Path)
    parser.add_argument("--efficiency", type=Path)
    args = parser.parse_args()
    try:
        groups = load_predictions(args.predictions, args.split)
        slices = slice_metrics(args.slices, groups, args.split) if args.slices else None
        args.output.mkdir(parents=True, exist_ok=True)
        metrics = score_plots(groups, args.split, args.output)
        write_csv(args.output / METRICS_FILE, metrics)
        if slices:
            write_csv(args.output / "slice_errors.csv", slices)
        if args.efficiency:
            efficiency_plot(args.efficiency, metrics, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
