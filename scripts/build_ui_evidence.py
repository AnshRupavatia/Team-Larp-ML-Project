"""Build precomputed UI evidence artifacts for the Data, Performance, Efficiency, and Errors tabs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from loan_default.config import AUDIT_MODELS, AUDIT_RUN, AUDIT_SPLITS, PROJECT_ROOT


def build_evidence(splits_dir: Path, run_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_cols"]
    threads = int(meta.get("threads", 2))

    train_df = pd.read_csv(splits_dir / "train_borrowers.csv", low_memory=False, dtype={"borrower_id": str})
    test_df = pd.read_csv(splits_dir / "test_borrowers.csv", low_memory=False, dtype={"borrower_id": str})
    test_preds = pd.read_csv(run_dir / "test_predictions.csv", dtype={"borrower_id": str})

    # 1. Wide test_predictions.parquet with probabilities + readable slicing columns
    wide = pd.DataFrame({
        "borrower_id": test_df["borrower_id"].str.strip(),
        "y": test_df["target"].astype(int),
        "Annual income": pd.to_numeric(test_df["AMT_INCOME_TOTAL"], errors="coerce"),
        "Employment (years)": -pd.to_numeric(test_df["DAYS_EMPLOYED"], errors="coerce") / 365.25,
        "Age (years)": -pd.to_numeric(test_df["DAYS_BIRTH"], errors="coerce") / 365.25,
        "Contract type": test_df["NAME_CONTRACT_TYPE"].fillna("Missing").astype(str),
        "Income source": test_df["NAME_INCOME_TYPE"].fillna("Missing").astype(str),
        "Education": test_df["NAME_EDUCATION_TYPE"].fillna("Missing").astype(str),
        "Household size": pd.to_numeric(test_df["CNT_FAM_MEMBERS"], errors="coerce"),
        "Bureau inquiries (past year)": pd.to_numeric(test_df["AMT_REQ_CREDIT_BUREAU_YEAR"], errors="coerce"),
        "Social-circle 30-day defaults": pd.to_numeric(test_df["DEF_30_CNT_SOCIAL_CIRCLE"], errors="coerce"),
        "Region rating": pd.to_numeric(test_df["REGION_RATING_CLIENT"], errors="coerce"),
        "Owns car": test_df["FLAG_OWN_CAR"].fillna("Missing").astype(str),
        "Owns real estate": test_df["FLAG_OWN_REALTY"].fillna("Missing").astype(str),
    })

    for model_id in AUDIT_MODELS:
        sub = test_preds[test_preds["model_id"] == model_id].assign(
            borrower_id=lambda d: d["borrower_id"].str.strip()
        ).set_index("borrower_id")
        mapped = wide["borrower_id"].map(sub["score"]).astype(float)
        if mapped.isna().any():
            raise ValueError(f"Unaligned borrower_id values for {model_id}")
        wide[f"p_{model_id}"] = mapped

    wide.to_parquet(out_dir / "test_predictions.parquet", index=False)

    # 2. Compact train_features.parquet for Data tab distributions & class balance
    train_ui = pd.DataFrame({
        "target": train_df["target"].astype(int),
        "Annual income": pd.to_numeric(train_df["AMT_INCOME_TOTAL"], errors="coerce"),
        "Employment (years)": -pd.to_numeric(train_df["DAYS_EMPLOYED"], errors="coerce") / 365.25,
        "Age (years)": -pd.to_numeric(train_df["DAYS_BIRTH"], errors="coerce") / 365.25,
        "Bureau inquiries (past year)": pd.to_numeric(train_df["AMT_REQ_CREDIT_BUREAU_YEAR"], errors="coerce"),
        "Social-circle 30-day defaults": pd.to_numeric(train_df["DEF_30_CNT_SOCIAL_CIRCLE"], errors="coerce"),
        "Household size": pd.to_numeric(train_df["CNT_FAM_MEMBERS"], errors="coerce"),
        "Days since ID change": -pd.to_numeric(train_df["DAYS_ID_PUBLISH"], errors="coerce"),
        "Days since phone change": -pd.to_numeric(train_df["DAYS_LAST_PHONE_CHANGE"], errors="coerce"),
        "Region population density": pd.to_numeric(train_df["REGION_POPULATION_RELATIVE"], errors="coerce"),
        "Contract type": train_df["NAME_CONTRACT_TYPE"].fillna("Missing").astype(str),
        "Income source": train_df["NAME_INCOME_TYPE"].fillna("Missing").astype(str),
        "Education": train_df["NAME_EDUCATION_TYPE"].fillna("Missing").astype(str),
        "Region rating": pd.to_numeric(train_df["REGION_RATING_CLIENT"], errors="coerce"),
    })
    train_ui.to_parquet(out_dir / "train_features.parquet", index=False)

    # 3. Correlation matrix of top 14 predictors most correlated with target
    num_cols = [c for c in meta["numeric_cols"] if c in train_df.columns]
    target_series = train_df["target"].astype(float)
    corrs = train_df[num_cols].apply(lambda s: s.corr(target_series)).dropna()
    top_corr_cols = corrs.abs().sort_values(ascending=False).head(14).index.tolist()
    corr_mat = train_df[[*top_corr_cols, "target"]].corr()
    corr_mat.to_csv(out_dir / "corr.csv")

    # 4. PCA variance export
    pca_src = run_dir / "pca_variance.csv"
    pca_df = pd.read_csv(pca_src)
    pca_df = pca_df.rename(columns={
        "explained_variance_ratio": "explained_ratio",
        "cumulative_explained_variance": "cumulative",
    })
    pca_df.to_csv(out_dir / "pca_variance.csv", index=False)

    # 5. Efficiency table combining fit time + audited RSS + batch/single-row latency + AUC/PR-AUC
    eff_run = pd.read_csv(run_dir / "efficiency.csv").set_index("model_id")
    audited_eff_path = PROJECT_ROOT / "results" / "audited" / "tables" / "efficiency.csv"
    eff_audited = pd.read_csv(audited_eff_path).set_index("model_id") if audited_eff_path.is_file() else None

    X_test = test_df[feature_cols]
    one_row = X_test.iloc[[0]]
    y_test = wide["y"].to_numpy()
    eff_rows = []
    for model_id in AUDIT_MODELS:
        model_path = run_dir / "models" / f"{model_id}.joblib"
        pipe = joblib.load(model_path)
        with threadpool_limits(threads):
            # Warm once then measure 5 batch runs + 100 single-row runs
            _ = pipe.predict_proba(X_test)[:, 1]
            batch_times = []
            for _ in range(5):
                t0 = time.perf_counter()
                _ = pipe.predict_proba(X_test)[:, 1]
                batch_times.append(time.perf_counter() - t0)
            predict_s = float(np.median(batch_times))

            _ = pipe.predict_proba(one_row)
            t0 = time.perf_counter()
            for _ in range(100):
                _ = pipe.predict_proba(one_row)
            single_ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p = wide[f"p_{model_id}"].to_numpy()
        peak_ram_mb = (
            float(eff_audited.loc[model_id, "incremental_peak_rss_mib"]) * 1.048576
            if eff_audited is not None and model_id in eff_audited.index
            else 0.0
        )
        eff_rows.append({
            "model_id": model_id,
            "train_s": float(eff_run.loc[model_id, "fit_seconds"]),
            "predict_s_test": predict_s,
            "predict_ms_per_1k": predict_s / len(X_test) * 1000.0 * 1000.0,
            "single_row_ms": single_ms,
            "model_mb": model_path.stat().st_size / 1e6,
            "peak_ram_mb": peak_ram_mb,
            "roc_auc": float(roc_auc_score(y_test, p)),
            "pr_auc": float(average_precision_score(y_test, p)),
        })
    pd.DataFrame(eff_rows).to_csv(out_dir / "efficiency.csv", index=False)

    machine = {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "threads": threads,
        "test_rows": len(X_test),
    }
    (out_dir / "machine_summary.json").write_text(json.dumps(machine, indent=2), encoding="utf-8")
    return machine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=AUDIT_SPLITS)
    parser.add_argument("--run", type=Path, default=AUDIT_RUN)
    parser.add_argument("--out", type=Path, default=AUDIT_RUN / "ui_evidence")
    args = parser.parse_args()
    machine = build_evidence(args.splits, args.run, args.out)
    print(json.dumps(machine, indent=2))


if __name__ == "__main__":
    main()
