"""Benchmark score and curve plots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve,
)

from loan_default.analysis.errors import error_metrics


def score_plots(groups, split, output):
    roc_fig, roc_ax = plt.subplots()
    pr_fig, pr_ax = plt.subplots()
    band_fig, band_ax = plt.subplots()
    metrics = []
    for model in groups:
        actual, score, thresholds, predicted = np.array(list(groups[model].values())).T
        auc = roc_auc_score(actual, score)
        ap = average_precision_score(actual, score)
        metrics.append({
            "model_id": model, "split": split, "threshold": thresholds[0],
            "roc_auc": auc, "average_precision": ap, "prevalence": actual.mean(),
            "brier": brier_score_loss(actual, score), "log_loss": log_loss(actual, score, labels=[0, 1]),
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
