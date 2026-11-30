"""Shared confusion counts and group error analysis."""

from sklearn.metrics import confusion_matrix, matthews_corrcoef

from loan_default.config import MODELS
from loan_default.utils import read_rows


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
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2 if (tp + fn) and (tn + fp) else None,
        "mcc": matthews_corrcoef(actual, predicted) if (tp + fn) and (tn + fp) else None,
    }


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
            for model in groups:
                actual, _, _, predicted = zip(*(groups[model][key] for key in keys))
                result = error_metrics(actual, predicted)
                rows.append({
                    "model_id": model, "split": split, "slice_name": name, "slice_value": value,
                    **result, "small_outcome_group": min(result["actual_positive"], result["actual_negative"]) < 20,
                })
    return rows
