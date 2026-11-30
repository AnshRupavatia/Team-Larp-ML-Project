"""Freeze validation decisions, rescore the holdout and publish aggregate evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")

from loan_default.analysis.audit_diagnostics import (
    efficiency_evidence, error_evidence, segment_plot, shap_evidence, training_visuals, visualize_scores,
)
from loan_default.analysis.audit_policies import arrays, calibration_evidence, fit_calibrators, freeze_policies, policy_evidence
from loan_default.analysis.eda import run_eda
from loan_default.analysis.efficiency import efficiency_plot
from loan_default.analysis.errors import slice_metrics
from loan_default.analysis.visualization import score_plots
from loan_default.config import AUDIT_MODELS, AUDIT_RUN, AUDIT_SPLITS, RAW_DATA_FILE, RESULTS_DIR
from loan_default.evaluate import load_predictions
from loan_default.score import score_saved_models, verify_manifest
from loan_default.utils import write_csv


def application_feature_evidence(name):
    first = name.split("_")[0]
    if name.startswith("AMT_REQ_CREDIT_BUREAU"):
        return "Published pre-application bureau inquiry lookbacks; verify vendor timestamps in deployment."
    if "_CNT_SOCIAL_CIRCLE" in name:
        return "Historical observations/defaults of the applicant's social circle; not the applicant's target. Assumed present in the application snapshot."
    if name.startswith("FLAG_DOCUMENT"):
        return "Document supplied in application; omit if scoring before collection."
    if name.endswith(("_AVG", "_MODE", "_MEDI")) or name in {"FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"}:
        return "Property/housing stock characteristics in application snapshot; missingness audited."
    if name in {"CODE_GENDER", "DAYS_BIRTH"}:
        return "Applicant demographic recorded at application; retain for benchmark, audit permissibility for deployment."
    if first == "DAYS":
        return "Application-relative lookback; no absolute origination date or performance window used."
    if "REGION" in name or "CITY" in name or name.endswith("_ADDRESS"):
        return "Application address, locality rating or correspondence flag; possible socioeconomic proxy."
    if name.startswith(("HOUR_APPR", "WEEKDAY_APPR")):
        return "Recorded process start; available once the application has started."
    return "Applicant, income, contact, asset or product attribute from the application snapshot; verify collection timestamps in deployment."


def assign_segments(train, test):
    columns = {
        "income_band": "AMT_INCOME_TOTAL",
        "employment_years_band": "DAYS_EMPLOYED",
    }
    for name, field in columns.items():
        reference, values = train[field], test[field]
        if field == "DAYS_EMPLOYED":
            reference, values = -reference / 365.25, -values / 365.25
        low, high = map(float, reference.quantile([1 / 3, 2 / 3]))
        test[name] = pd.cut(values, [-float("inf"), low, high, float("inf")],
                            labels=["lower", "middle", "upper"], duplicates="raise").astype("string").fillna("missing")
        columns[name] = [low, high]
    group_fields = ("NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE")
    for name in group_fields:
        test[name] = test[name].astype("string").fillna("missing")
    groups = list(columns) + list(group_fields)
    assignments = test[["borrower_id", *groups]].melt(
        id_vars="borrower_id", var_name="slice_name", value_name="slice_value")
    return assignments.assign(split="test"), columns


def summarize_data(splits, raw, train, meta, tables):
    summary = json.loads((splits / "audit_summary.json").read_text(encoding="utf-8"))
    with raw.open("rb") as stream:
        summary["raw_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    summary["numeric_features"] = len(meta["numeric_cols"])
    summary["categorical_features"] = len(meta["categorical_cols"])
    summary["raw_predictors"] = summary["raw_columns"] - 2
    ledger = pd.read_csv(splits / "feature_decisions.csv")
    keep = ledger["decision"].eq("keep")
    ledger.loc[keep, "reason"] = ledger.loc[keep, "column_name"].map(application_feature_evidence)
    ledger.to_csv(tables / "feature_decisions.csv", index=False)
    train[meta["numeric_cols"]].describe().T.to_csv(tables / "numeric_summary.csv")
    counts = []
    for field in meta["categorical_cols"]:
        for value, count in train[field].astype("string").fillna("<missing>").value_counts().items():
            counts.append({"feature": field, "category": value, "count": count})
    write_csv(tables / "categorical_summary.csv", counts)
    return summary


def evaluate(raw, splits, run, output):
    figures, tables = output / "figures", output / "tables"
    for folder in (figures, tables, run / "test", run / "validation"):
        folder.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    if tuple(meta["model_ids"]) != AUDIT_MODELS:
        raise ValueError("Audited training must finish before evaluation")
    feature_cols, threads = meta["feature_cols"], meta["threads"]
    validation = load_predictions(run / "predictions.csv", "validation")
    selected = max(validation, key=lambda model: roc_auc_score(*arrays(validation[model])))
    thresholds, calibrators = freeze_policies(validation), fit_calibrators(validation)
    review_cutoffs = {model: float(pd.Series(arrays(records)[1]).quantile(.80))
                      for model, records in validation.items()}
    (run / "frozen_policy.json").write_text(
        json.dumps({"model_id": selected, "thresholds": thresholds, "review_cutoffs": review_cutoffs}, indent=2),
        encoding="utf-8")
    write_csv(tables / "validation_metrics.csv", score_plots(validation, "validation", run / "validation"))
    copyfile(tables / "validation_metrics.csv", run / "validation" / "metrics.csv")

    def read(name):
        return pd.read_csv(splits / f"{name}.csv", dtype={"borrower_id": "string"}, low_memory=False)

    manifest = read("split_manifest")
    train, valid, holdout = (read(f"{split}_borrowers") for split in ("train", "validation", "test"))
    for frame, split in zip((train, valid, holdout), ("train", "validation", "test")):
        verify_manifest(frame, manifest, split)
    print("Validation selections frozen. Scoring the held-out applications.", flush=True)
    with threadpool_limits(threads):
        score_saved_models(holdout, run / "models", run / "test_predictions.csv", "test",
                           threshold=meta["threshold"], feature_cols=feature_cols, model_ids=AUDIT_MODELS)
    test = load_predictions(run / "test_predictions.csv", "test")
    benchmark = score_plots(test, "test", figures)
    write_csv(tables / "test_metrics.csv", benchmark)
    efficiency_plot(run / "efficiency.csv", benchmark, figures)
    (figures / "efficiency_summary.csv").unlink()

    print("Building aggregate EDA, visualizations, error profiles and policies.", flush=True)
    summary = summarize_data(splits, raw, train, meta, tables)
    assignments, boundaries = assign_segments(train, holdout)
    assignments.to_csv(run / "slice_assignments.csv", index=False)
    write_csv(tables / "fixed_threshold_slice_errors.csv", slice_metrics(run / "slice_assignments.csv", test, "test"))
    review_groups = {
        model: {key: (truth, score, review_cutoffs[model], int(score >= review_cutoffs[model]))
                for key, (truth, score, _, _) in records.items()}
        for model, records in test.items()
    }
    slices = slice_metrics(run / "slice_assignments.csv", review_groups, "test")
    write_csv(tables / "slice_errors.csv", slices)
    run_eda(train, figures / "eda", feature_cols=feature_cols)
    models = {name: joblib.load(run / "models" / f"{name}.joblib") for name in AUDIT_MODELS}
    with threadpool_limits(threads):
        training_visuals(train, feature_cols, models, tables, figures)
        shap_evidence(models["xgboost"], holdout, feature_cols, tables, figures)
    visualize_scores(test, figures)
    error_evidence(review_groups, holdout, thresholds, tables, figures)
    segment_plot(slices, figures)
    efficiency_evidence(models, valid, feature_cols, run, tables, figures, threads)
    policy_evidence(validation, test, thresholds, tables, figures, selected)
    calibration_evidence(test, calibrators, tables, figures)
    for name in ("roc.png", "confusion_matrices.png"):
        copyfile(figures / name, run / "test" / name)
    for name in ("cv_search.csv", "pca_variance.csv", "frozen_policy.json"):
        copyfile(run / name, tables / name)
    copyfile(tables / "validation_cost_grid.csv", run / "validation_cost_grid.csv")
    copyfile(tables / "test_metrics.csv", run / "test" / "metrics.csv")
    pca = meta["pca_report"].copy()
    pca.pop("explained_variance_ratio")
    summary.update(selected_model=selected, pca=pca, seed=meta["seed"], threads=threads,
                   segment_boundaries=boundaries, benchmark_threshold=meta["threshold"],
                   serialization_max_abs_diff=meta["demo_reload_max_abs_diff"])
    (tables / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW_DATA_FILE)
    parser.add_argument("--splits", type=Path, default=AUDIT_SPLITS)
    parser.add_argument("--run", type=Path, default=AUDIT_RUN)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "audited")
    args = parser.parse_args()
    evaluate(args.raw, args.splits, args.run, args.output)


if __name__ == "__main__":
    main()
