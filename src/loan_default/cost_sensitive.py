"""Fit illustrative lending policy thresholds on validation and report held-out costs."""

import argparse
import json
from itertools import groupby
from pathlib import Path

from sklearn.metrics import roc_auc_score

from loan_default.config import DEFAULT_THRESHOLD, MODELS
from loan_default.evaluate import load_predictions, write_csv

RATIOS = (5, 10, 20)


def best_threshold(records, ratio):
    """Minimize cost; prefer fewer declines when costs tie."""
    ranked = sorted(records, key=lambda row: row[1], reverse=True)
    missed = sum(row[0] for row in ranked)
    false_declines = 0
    best_cost, threshold = ratio * missed, None
    for score, tied in groupby(ranked, key=lambda row: row[1]):
        for actual, *_ in tied:
            missed -= actual
            false_declines += 1 - actual
        cost = ratio * missed + false_declines
        if cost < best_cost:
            best_cost, threshold = cost, score
    return threshold


def fit_policies(groups):
    def auc(model):
        actual, score, *_ = zip(*groups[model].values())
        return roc_auc_score(actual, score)

    model = max(MODELS, key=auc)
    records = list(groups[model].values())
    return {
        "model_id": model,
        "thresholds": {str(ratio): best_threshold(records, ratio) for ratio in RATIOS},
    }


def compare_policies(records, thresholds):
    result = []
    for ratio in RATIOS:
        for name, threshold in (
            ("validation minimum cost", thresholds[str(ratio)]),
            ("fixed 0.50", DEFAULT_THRESHOLD),
            ("approve all", None),
        ):
            declined = missed = false_declines = 0
            for actual, score, *_ in records:
                reject = threshold is not None and score >= threshold
                declined += reject
                missed += actual and not reject
                false_declines += reject and not actual
            result.append({
                "cost_ratio": ratio, "policy": name, "decline_threshold": threshold,
                "approval_rate": 1 - declined / len(records),
                "missed_adverse": missed, "false_declines": false_declines,
                "cost_per_1000": 1000 * (ratio * missed + false_declines) / len(records),
            })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    compare = commands.add_parser("compare")
    for command in (fit, compare):
        command.add_argument("predictions", type=Path)
        command.add_argument("--output", type=Path, required=True)
    compare.add_argument("--rules", type=Path, required=True)
    args = parser.parse_args()
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.command == "fit":
            rules = fit_policies(load_predictions(args.predictions, "validation"))
            args.output.write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")
        else:
            rules = json.loads(args.rules.read_text(encoding="utf-8"))
            groups = load_predictions(args.predictions, "test")
            records = list(groups[rules["model_id"]].values())
            write_csv(args.output, compare_policies(records, rules["thresholds"]))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f"Policy evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
