"""Evaluate the shared prediction export and write aggregate course figures."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

MODELS = (
    "pca_logistic", "decision_tree", "random_forest", "adaboost",
    "gradient_boosting", "xgboost", "logistic_reference",
)
PREDICTION_FIELDS = {
    "model_id", "split", "borrower_id", "y_true", "score", "threshold", "y_pred",
}


def read_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            if any(row.get(key) is None for key in required):
                raise ValueError(f"{path.name}:{line}: incomplete row")
            yield line, row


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

    if groups.keys() != set(MODELS):
        missing = sorted(set(MODELS) - groups.keys())
        extra = sorted(groups.keys() - set(MODELS))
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
    return groups


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def error_metrics(actual, predicted):
    tn, fp, fn, tp = map(int, confusion_matrix(actual, predicted, labels=[0, 1]).ravel())
    return {
        "n": tn + fp + fn + tp, "actual_positive": fn + tp, "actual_negative": tn + fp,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "false_positive_rate": ratio(fp, fp + tn), "false_negative_rate": ratio(fn, fn + tp),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_plots(groups, split, output):
    roc_fig, roc_ax = plt.subplots()
    pr_fig, pr_ax = plt.subplots()
    band_fig, band_ax = plt.subplots()
    metrics = []
    for model in MODELS:
        actual, score, thresholds, predicted = np.array(list(groups[model].values())).T
        auc = roc_auc_score(actual, score)
        ap = average_precision_score(actual, score)
        metrics.append({
            "model_id": model, "split": split, "threshold": thresholds[0],
            "roc_auc": auc, "average_precision": ap, "prevalence": actual.mean(),
            **error_metrics(actual, predicted),
        })
        fpr, tpr, _ = roc_curve(actual, score)
        precision, recall, _ = precision_recall_curve(actual, score)
        roc_ax.plot(fpr, tpr, label=f"{model} ({auc:.3f})")
        pr_ax.step(recall, precision, where="post", label=f"{model} ({ap:.3f})")
        bands = np.minimum((score * 10).astype(int), 9)
        band_x, band_y = [], []
        for band in np.unique(bands):
            present = bands == band
            band_x.append(score[present].mean())
            band_y.append(actual[present].mean())
        band_ax.plot(band_x, band_y, marker="o", label=model)
    roc_ax.plot([0, 1], [0, 1], "--", color="grey", label="No skill")
    pr_ax.axhline(metrics[0]["prevalence"], linestyle="--", color="grey", label="Prevalence")
    band_ax.plot([0, 1], [0, 1], "--", color="grey", label="Equal score and rate")
    for fig, ax, name, x, y in (
        (roc_fig, roc_ax, "roc", "False positive rate", "True positive rate"),
        (pr_fig, pr_ax, "precision_recall", "Recall", "Precision"),
        (band_fig, band_ax, "score_bands", "Mean model score within band", "Observed adverse rate"),
    ):
        ax.set(xlabel=x, ylabel=y, title=f"{split.title()} · {name.replace('_', ' ')}")
        ax.legend(fontsize=7)
        fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    return metrics


def slice_metrics(path, groups, split):
    """Consume preassigned slice labels. Define their boundaries before viewing test results."""
    slices = {}
    for _, row in read_rows(path, {"borrower_id", "split", "slice_name", "slice_value"}):
        if row["split"] != split:
            continue
        key = row["borrower_id"].strip()
        name, value = row["slice_name"].strip(), row["slice_value"].strip()
        if not name or not value or key not in groups[MODELS[0]]:
            raise ValueError("Slice rows need a nonblank name and group plus a known borrower ID")
        assignments = slices.setdefault(name, {})
        if key in assignments:
            raise ValueError(f"{name}: borrower has multiple slice labels")
        assignments[key] = value
    if not slices:
        raise ValueError(f"No slice assignments for {split}")
    rows = []
    for name, assignments in slices.items():
        if assignments.keys() != groups[MODELS[0]].keys():
            raise ValueError(f"{name}: slice assignments must cover all borrowers in {split}")
        for value in sorted(set(assignments.values())):
            keys = [key for key, assigned in assignments.items() if value == assigned]
            for model in MODELS:
                actual, _, _, predicted = zip(*(groups[model][key] for key in keys))
                result = error_metrics(actual, predicted)
                rows.append({
                    "model_id": model, "split": split, "slice_name": name, "slice_value": value,
                    **result, "small_outcome_group": min(result["actual_positive"], result["actual_negative"]) < 20,
                })
    return rows


def efficiency_plot(path, metrics, output):
    fields = {"model_id", "fit_seconds", "inference_ms_per_1000", "model_size_mib", "machine", "threads"}
    rows = list(read_rows(path, fields))
    if len(rows) != len(MODELS) or {row["model_id"] for _, row in rows} != set(MODELS):
        raise ValueError("Efficiency export needs one record per model")
    settings = {(row["machine"].strip(), int(row["threads"])) for _, row in rows}
    if len(settings) != 1 or any(not machine or threads < 1 for machine, threads in settings):
        raise ValueError("Efficiency measurements must share the same machine and thread budget")
    aucs = {row["model_id"]: row["roc_auc"] for row in metrics}
    fig, ax = plt.subplots()
    results = []
    for _, row in rows:
        model = row["model_id"]
        timing = {key: float(row[key]) for key in ("fit_seconds", "inference_ms_per_1000", "model_size_mib")}
        if not all(np.isfinite(value) and value > 0 for value in timing.values()):
            raise ValueError(f"{model}: efficiency values must be finite and positive")
        ax.scatter(timing["fit_seconds"], aucs[model], label=model)
        results.append({"model_id": model, **timing, "roc_auc": aucs[model],
                        "machine": row["machine"], "threads": int(row["threads"])})
    ax.set(xscale="log", xlabel="End-to-end fit time (seconds)", ylabel="ROC AUC",
           title="Training time and predictive performance")
    ax.legend(fontsize=7)
    fig.savefig(output / "efficiency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    write_csv(output / "efficiency_summary.csv", results)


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
        write_csv(args.output / "metrics.csv", metrics)
        if slices:
            write_csv(args.output / "slice_errors.csv", slices)
        if args.efficiency:
            efficiency_plot(args.efficiency, metrics, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
