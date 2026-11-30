"""Build all-model visualization, efficiency, and error evidence."""

from itertools import combinations
from threading import Event, Thread

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import confusion_matrix
from sklearn.tree import export_text
from threadpoolctl import threadpool_limits
from xgboost import DMatrix

from loan_default.analysis.audit_policies import arrays
from loan_default.analysis.errors import error_metrics
from loan_default.models import positive_scores


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def visualize_scores(groups, figures):
    hist, hist_axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    matrices, matrix_axes = plt.subplots(3, 3, figsize=(9, 8))
    for hax, maxis, (model, records) in zip(hist_axes.flat, matrix_axes.flat, groups.items()):
        truth, score = arrays(records)
        flags = np.array([r[3] for r in records.values()])
        for label, color in ((0, "#2563a5"), (1, "#b65020")):
            hax.hist(score[truth == label], bins=np.linspace(0, 1, 31), density=True,
                     histtype="step", linewidth=1.5, color=color, label=f"Actual {label}")
        hax.set_title(model.replace("_", " "))
        matrix = confusion_matrix(truth, flags, labels=[0, 1])
        maxis.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            maxis.text(j, i, f"{value:,}", ha="center", va="center",
                       color="white" if value > matrix.max() * .55 else "#18324a")
        maxis.set(title=model.replace("_", " "), xticks=[0, 1], yticks=[0, 1])
    hist_axes.flat[0].legend(fontsize=7)
    hist.suptitle("Held-out score distributions by observed class")
    hist.supxlabel("Raw model score")
    hist.supylabel("Class-normalized density")
    matrices.suptitle("Held-out confusion counts at 0.50")
    matrices.supxlabel("Predicted class")
    matrices.supylabel("Observed class")
    save(hist, figures / "score_histograms.png")
    save(matrices, figures / "confusion_matrices.png")


def training_visuals(train, features, models, tables, figures):
    keys = ["AMT_INCOME_TOTAL", "DAYS_EMPLOYED", "DAYS_BIRTH", "CNT_CHILDREN", "CNT_FAM_MEMBERS",
            "REGION_POPULATION_RELATIVE", "HOUR_APPR_PROCESS_START", "DAYS_REGISTRATION",
            "DAYS_ID_PUBLISH", "OBS_30_CNT_SOCIAL_CIRCLE", "AMT_REQ_CREDIT_BUREAU_YEAR"]
    columns = [name for name in keys if name in features]
    corr = train[[*columns, "target"]].corr()
    corr.to_csv(tables / "correlation.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    names = corr.columns
    ax.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)),
           xticklabels=names, yticklabels=names, title="Training correlations: selected inputs and target")
    ax.tick_params(axis="x", rotation=85, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    save(fig, figures / "correlation.png")

    example = train.sample(min(1800, len(train)), random_state=42)
    pipe = models["pca_logistic"]
    projection = pipe[:-1].transform(example[features])
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color in ((0, "#2563a5"), (1, "#b65020")):
        mask = example.target.to_numpy() == label
        ax.scatter(projection[mask, 0], projection[mask, 1], s=12, alpha=.35,
                   color=color, label=f"Actual {label}")
    ax.set(xlabel="Principal component 1", ylabel="Principal component 2",
           title="Two-dimensional projection using training-fitted PCA")
    ax.legend()
    save(fig, figures / "pca_projection.png")
    ratios = pipe["pca"].explained_variance_ratio_
    cumulative = ratios.cumsum()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(ratios) + 1), cumulative)
    ax.axhline(.95, color="#b65020", linestyle="--", label="Selection target")
    ax.set(xlabel="Retained components", ylabel="Cumulative explained variance",
           title="Variance explained by retained training components")
    ax.legend()
    save(fig, figures / "pca_variance.png")

    tree = models["decision_tree"]
    rule_text = export_text(tree["classifier"], feature_names=list(tree[0].get_feature_names_out()), max_depth=3)
    (tables / "decision_tree_rules.txt").write_text(rule_text, encoding="utf-8")


def error_evidence(test, test_rows, thresholds, tables, figures):
    template = next(iter(test.values()))
    indexed = test_rows.set_index("borrower_id").loc[list(template)]
    truth = np.array([row[0] for row in template.values()])
    predicted, confident, fairness, profiles = {}, [], [], []
    for model, records in test.items():
        ordered = np.array([records[key] for key in template])
        score, cut, fixed = ordered[:, 1], ordered[0, 2], ordered[:, 3].astype(int)
        predicted[model] = fixed
        profiles.append({"model_id": model, "threshold": cut, **error_metrics(truth, fixed)})
        for label, kind in ((0, "false positive"), (1, "false negative")):
            errors = np.flatnonzero((truth == label) & (fixed != label))
            # Publish example cohorts only. No identifiers or individual applicant records.
            order = np.argsort(-np.abs(score[errors] - cut), kind="stable")
            examples = errors[order[:10]]
            all_errors = indexed.iloc[errors]
            confident.append({"model_id": model, "error_type": kind, "n_errors": len(errors),
                              "all_error_median_income": all_errors["AMT_INCOME_TOTAL"].median(),
                              "all_error_median_employed_years": -all_errors["DAYS_EMPLOYED"].median() / 365.25,
                              "top_examples_n": len(examples), "median_score": np.median(score[examples]) if len(examples) else None,
                              "median_income": indexed.iloc[examples]["AMT_INCOME_TOTAL"].median() if len(examples) else None})
        cutoff = thresholds[model]["10"]
        flags = score >= cutoff if cutoff is not None else np.zeros(len(score), bool)
        for group, subset in indexed.groupby("income_band", observed=True, sort=False):
            mask = indexed.index.isin(subset.index)
            fairness.append({"model_id": model, "income_band": group, **error_metrics(truth[mask], flags[mask])})
    pd.DataFrame(confident).to_csv(tables / "confident_error_cohorts.csv", index=False)
    pd.DataFrame(fairness).to_csv(tables / "income_policy_errors.csv", index=False)
    pd.DataFrame(profiles).to_csv(tables / "review_capacity_metrics.csv", index=False)

    names = list(predicted)
    disagree = pd.DataFrame(0.0, index=names, columns=names)
    overlap = pd.DataFrame(1.0, index=names, columns=names)
    for a, b in combinations(names, 2):
        disagree.loc[a, b] = disagree.loc[b, a] = np.mean(predicted[a] != predicted[b])
        e1, e2 = predicted[a] != truth, predicted[b] != truth
        union = np.sum(e1 | e2)
        overlap.loc[a, b] = overlap.loc[b, a] = np.sum(e1 & e2) / union if union else 1
    disagree.to_csv(tables / "model_disagreement.csv")
    overlap.to_csv(tables / "error_overlap.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(overlap, vmin=0, vmax=1, cmap="Blues")
    ax.set(xticks=np.arange(len(names)), yticks=np.arange(len(names)),
           xticklabels=names, yticklabels=names, title="Test error overlap at validation review cutoffs (Jaccard)")
    ax.tick_params(axis="x", rotation=75)
    fig.colorbar(image, ax=ax)
    save(fig, figures / "error_overlap.png")


def segment_plot(rows, figures):
    frame = pd.DataFrame(rows)
    income = frame[frame.slice_name == "income_band"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in zip(axes, ("false_positive_rate", "false_negative_rate"), ("False positive rate", "False negative rate")):
        for model, group in income.groupby("model_id", sort=False):
            ax.plot(group.slice_value, group[metric], "o-", label=model, alpha=.8)
        ax.set(xlabel="Training-defined income band", ylabel=label)
    axes[0].legend(fontsize=7)
    fig.suptitle("Held-out income segments at validation review cutoffs")
    save(fig, figures / "income_segment_errors.png")


def complexity(estimator):
    if hasattr(estimator, "tree_"):
        return 1, estimator.tree_.node_count, None
    if hasattr(estimator, "estimators_"):
        trees = np.asarray(estimator.estimators_, dtype=object).ravel()
        return len(trees), sum(tree.tree_.node_count for tree in trees), None
    if hasattr(estimator, "get_booster"):
        return estimator.get_booster().num_boosted_rounds(), len(estimator.get_booster().trees_to_dataframe()), None
    if hasattr(estimator, "booster_"):
        trees = estimator.booster_.dump_model()["tree_info"]
        return len(trees), sum(2 * tree["num_leaves"] - 1 for tree in trees), None
    if hasattr(estimator, "tree_count_"):
        return estimator.tree_count_, int(np.sum(2 * estimator.get_tree_leaf_counts() - 1)), None
    return None, None, estimator.coef_.size + estimator.intercept_.size


def inference_rss(pipe, sample, threads):
    process = psutil.Process()
    baseline = process.memory_info().rss
    values = [baseline]
    done = Event()

    def poll():
        while not done.wait(.01):
            values.append(process.memory_info().rss)

    worker = Thread(target=poll, daemon=True)
    worker.start()
    try:
        with threadpool_limits(threads):
            for _ in range(3):
                positive_scores(pipe, sample)
                values.append(process.memory_info().rss)
    finally:
        done.set()
        worker.join()
    return baseline / 2**20, max(values) / 2**20, (max(values) - baseline) / 2**20


def efficiency_evidence(models, validation, features, run, tables, figures, threads):
    timings = pd.read_csv(run / "efficiency.csv").drop(columns="machine")
    rows = []
    sample = validation[features].iloc[:1000]
    for model, pipe in models.items():
        trees, nodes, coefficients = complexity(pipe["classifier"])
        base, peak, increase = inference_rss(pipe, sample, threads)
        rows.append({"model_id": model, "trees": trees, "nodes": nodes, "lr_parameters": coefficients,
                     "baseline_rss_mib": base, "peak_rss_mib": peak, "incremental_peak_rss_mib": increase})
    joined = timings.merge(pd.DataFrame(rows), on="model_id", validate="one_to_one")
    joined.to_csv(tables / "efficiency.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, field, title in zip(axes, ("inference_ms_per_1000", "model_size_mib", "incremental_peak_rss_mib"),
                               ("Inference ms / 1,000", "Pipeline size (MiB)", "Peak incremental RSS (MiB)")):
        ax.barh(joined.model_id[::-1], joined[field][::-1], color="#2563a5")
        ax.set_xlabel(title)
    fig.suptitle("All-model latency, storage and observed inference memory")
    save(fig, figures / "efficiency_resources.png")


def shap_evidence(pipe, test, features, tables, figures):
    """XGBoost native TreeSHAP contributions on a seeded held-out sample."""
    sample = test[features].sample(min(250, len(test)), random_state=42)
    encoded = pipe[0].transform(sample)
    names = pipe[0].get_feature_names_out()
    matrix = DMatrix(encoded, nthread=2)
    booster = pipe["classifier"].get_booster()
    contributions = booster.predict(matrix, pred_contribs=True)
    raw = booster.predict(matrix, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), raw, atol=1e-5)
    values = contributions[:, :-1]
    magnitude = np.abs(values).mean(axis=0)
    top = np.argsort(magnitude)[-10:]
    pd.DataFrame({"encoded_feature": names, "mean_absolute_shap": magnitude}).sort_values(
        "mean_absolute_shap", ascending=False).to_csv(tables / "xgboost_shap.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(42)
    for y, idx in enumerate(top):
        column = encoded[:, idx]
        scale = max(float(np.ptp(column)), 1e-9)
        ax.scatter(values[:, idx], y + rng.normal(0, .08, len(column)), s=8, alpha=.4,
                   c=(column - column.min()) / scale, cmap="coolwarm", vmin=0, vmax=1)
    ax.axvline(0, color="gray")
    ax.set(yticks=np.arange(len(top)), yticklabels=names[top], xlabel="TreeSHAP contribution to log-odds",
           title="XGBoost: encoded feature contributions (blue low, red high)")
    save(fig, figures / "xgboost_shap.png")
