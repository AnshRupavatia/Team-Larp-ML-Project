"""Compare recorded benchmark runtime and serialized size."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from loan_default.config import MODELS
from loan_default.utils import read_rows, write_csv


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
