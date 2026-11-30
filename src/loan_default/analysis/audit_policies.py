"""Freeze cost and calibration choices on validation, then assess test results."""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
import matplotlib.pyplot as plt

from loan_default.cost_sensitive import best_threshold

RATIOS = (2, 5, 10, 20, 50)


def freeze_policies(validation):
    return {model: {str(r): best_threshold(records.values(), r) for r in RATIOS}
            for model, records in validation.items()}


def arrays(records):
    actual, scores, *_ = np.asarray(list(records.values())).T
    return actual.astype(int), scores


def policy_evidence(validation, test, thresholds, tables, figures, selected):
    rows, curves = [], []
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for ax, (model, test_records) in zip(axes.flat, test.items()):
        truth, score = arrays(test_records)
        yval, sval = arrays(validation[model])
        # The grid is for display only; exact optima consider every distinct score.
        grid = np.linspace(0, 1, 101)
        for ratio in RATIOS:
            optimum = thresholds[model][str(ratio)]
            for policy, threshold in (("validation optimum", optimum), ("fixed 0.50", .5),
                                      ("approve all", None), ("approve none", 0.0)):
                flags = score >= threshold if threshold is not None else np.zeros(len(score), bool)
                fn, fp = int(np.sum((truth == 1) & ~flags)), int(np.sum((truth == 0) & flags))
                rows.append({"model_id": model, "ratio": ratio, "policy": policy, "threshold": threshold,
                             "approval_rate": 1 - flags.mean(), "missed_adverse": fn,
                             "false_flags": fp, "caught_adverse": int(np.sum((truth == 1) & flags)),
                             "cost_per_1000": 1000 * (ratio * fn + fp) / len(truth)})
            cost = []
            for cut in grid:
                flags = sval >= cut
                fn, fp = int(np.sum((yval == 1) & ~flags)), int(np.sum((yval == 0) & flags))
                cost.append(1000 * (ratio * fn + fp) / len(yval))
                curves.append({"model_id": model, "ratio": ratio, "threshold": cut,
                               "cost_per_1000": cost[-1]})
            ax.plot(grid, cost, label=f"{ratio}:1")
            if optimum is not None:
                ax.axvline(optimum, color=ax.lines[-1].get_color(), alpha=.25)
        ax.set_title(model.replace("_", " ").title())
    fig.supxlabel("Validation score threshold")
    fig.supylabel("Simulated cost per 1,000 applications")
    fig.suptitle("Validation cost curves and exact frozen optima")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figures / "cost_curves.png", dpi=145)
    plt.close(fig)
    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "policies.csv", index=False)
    pd.DataFrame(curves).to_csv(tables / "validation_cost_grid.csv", index=False)

    optimal = frame[frame.policy == "validation optimum"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for model, group in optimal.groupby("model_id", sort=False):
        ax.plot(group.ratio, group.threshold, "o-", label=model, linewidth=2 if model == selected else 1)
    ax.set(xscale="log", xlabel="Miss cost / false-flag cost", ylabel="Frozen threshold",
           title="Policy threshold sensitivity across models")
    ax.set_xticks(RATIOS, labels=[f"{r}:1" for r in RATIOS])
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "cost_sensitivity.png", dpi=145)
    plt.close(fig)


def fit_calibrators(validation):
    result = {}
    for model, records in validation.items():
        truth, scores = arrays(records)
        result[model] = (
            LogisticRegression(C=1e6, random_state=42).fit(log_odds(scores), truth),
            IsotonicRegression(out_of_bounds="clip").fit(scores, truth),
        )
    return result


def log_odds(scores):
    clipped = np.clip(scores, 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def calibration_evidence(test, calibrators, tables, figures):
    rows = []
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for ax, (model, records) in zip(axes.flat, test.items()):
        truth, score = arrays(records)
        sigmoid, isotonic = calibrators[model]
        for name, output in (("raw", score), ("sigmoid", sigmoid.predict_proba(log_odds(score))[:, 1]),
                             ("isotonic", isotonic.predict(score))):
            observed, predicted = calibration_curve(truth, output, n_bins=8, strategy="quantile")
            ax.plot(predicted, observed, "o-", label=name)
            rows.append({"model_id": model, "method": name, "brier": brier_score_loss(truth, output),
                         "log_loss": log_loss(truth, output, labels=[0, 1])})
        ax.axline((0, 0), slope=1, color="grey", linestyle="--")
        ax.set_title(model.replace("_", " ").title())
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel("Mean predicted score")
    fig.supylabel("Observed adverse rate")
    fig.suptitle("Held-out calibration, mappings fitted on validation")
    fig.tight_layout()
    fig.savefig(figures / "calibration.png", dpi=145)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(tables / "calibration.csv", index=False)
