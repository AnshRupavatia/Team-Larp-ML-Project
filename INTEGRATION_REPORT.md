# RiskLens integration report

The release branch is `integrate/ui-into-main`. Its base is `b27b033`, tagged locally as `pre-ui-integration`. The UI source was `origin/ansh_frontend` at `91101d6`. The original checkout’s uncommitted PDF edit was kept in that checkout.

## What was integrated

The release imports RiskLens and the hybrid data, performance, efficiency and error-analysis views. Main’s previous UI was archived under `archive/app_before_redesign` and its browser checker was pointed there. The incoming duplicate archive was skipped. The only runtime pin added is `plotly==7.2.0`. Only the Run the UI section of README changed. Model and dataset files, modelling code, metrics and results, notebooks, the report and rubric evidence keep the baseline Git contents.

## Artifact wiring

| Location | Files and schema checked |
| --- | --- |
| `models/audited` | `input_schema.json` supplies feature names, numeric and categorical definitions and defaults. `run_metadata.json` supplies the trained feature order, pipeline IDs, threshold and PCA target. All nine `models/<model_id>.joblib` pipelines record the same 114 feature names in that order. |
| Saved run evidence | `validation_cost_grid.csv` supplies `model_id, ratio, threshold, cost_per_1000`. `test_predictions.csv` supplies held-out scores and outcomes for the live curves and exploratory errors. `slice_assignments.csv` supplies one row per holdout application and subgroup definition for the selected slice. As an earlier-bundle compatibility path, the app can read `test/metrics.csv` or `validation/metrics.csv`. |
| Prepared splits | `data/processed/audited/train_borrowers.csv` supplies the selected training feature and target. `test_borrowers.csv` supplies a seeded sample for the aggregate grouped Shapley view and the five-row parity check. |
| Published statistics | `run_summary.json`, `test_metrics.csv`, `validation_metrics.csv`, `efficiency.csv`, `cv_search.csv`, `calibration.csv`, and `policies.csv` supply cohort values, per-model metrics, resources, folds, calibration metrics and frozen policy outcomes. Model rows align on `model_id`. |
| Published diagnostic evidence | `correlation.csv`, `pca_variance.csv`, `review_capacity_metrics.csv`, `slice_errors.csv`, `fixed_threshold_slice_errors.csv`, `error_overlap.csv`, `model_disagreement.csv`, `confident_error_cohorts.csv`, `xgboost_shap.csv`, and `figures/eda/eda_summary.json` supply the labelled diagnostic series. |
| Published figure fallbacks | `roc.png`, `precision_recall.png`, `calibration.png`, and `eda/feature_distributions.png` under `results/audited/figures` keep the published evidence available on views with optional local inputs. |

The exported schema groups fields by type. The integrated UI reorders the fields to the training metadata order and rejects inconsistent feature sets or any loaded model with a different recorded order. This adjustment is limited to UI inputs. The cost ratios come from the saved grid and the PCA target comes from the run metadata. Chart binning, the optional 24-row grouped attribution sample, and the 10-percentage-point high-risk presentation band are analytical or display settings. The assessment presents actual model probabilities and the exact flag from the selected threshold.

The checked headlines are 120,000 applications, 114 source predictors, LightGBM held-out ROC AUC 0.6807 and average precision 0.1642, and logistic regression validation ROC AUC 0.6683. At 10:1, the frozen logistic cutoff displays as 0.0961 and its held-out cost as 627.67 per 1,000.

## Five-row inference parity

The five fixed holdout positions were 0, 17, 233, 1001 and 17999. The UI received CSV inputs with the same values, and the reference used `loan_default.score.score_saved_models` with the original frozen pipelines. All 45 scores agreed within the absolute tolerance of `1e-12` and all flags matched. In the fresh environment the maximum observed delta was `2.78e-17` for Random Forest. The other eight models had zero observed delta. The test writes reference scores only into its temporary directory with synthetic QA identifiers.

## Release verification

A fresh Python 3.12 virtual environment installed `requirements.txt`, the editable project with test extras, and the existing report/browser QA requirements. `pip check` found no broken requirements. The complete suite passed **34 tests and four subtests**. Both model directories and the prepared split were linked locally as ignored paths so the artifact-backed tests could use the verified files.

| UI requirement | Result and evidence |
| --- | --- |
| Live Streamlit app and real model integration | **PASS.** The documented `python -m app.launch --run models/audited` launcher ran the integrated UI. Five-row score parity held for every model. |
| Single-row inputs, flags and risk result | **PASS.** Browser checks scored the default case, blank income and high numeric income. They verified reset, persistence and cutoffs at 0 and 1. |
| All-model selection and comparison | **PASS.** Chrome selected all nine models and verified the comparison and its score chart. |
| Benchmark, ROC, confusion and explanations | **PASS.** Chrome visited ranking curves, confusion, calibration, efficiency, local XGBoost TreeSHAP, global explanations and methodology. The Data & PCA and Error analysis pages matched published evidence. |
| Batch upload, download and illustrative policy | **PASS.** Chrome verified malformed and empty CSV errors, valid two-row scoring and download parity. The policy page exposed the ratio slider, exact frozen cutoff, four-policy comparison and sensitivity chart. |
| Launch and reproduce | **PASS.** The new browser checks and the original report-screenshot check both passed in the fresh environment. Eleven new captures are available under `docs/figures_for_report`. |

The nine-page run captured no browser console errors or warnings. The standalone test runners emit Streamlit’s bare-mode cache and context notices while importing helpers in a test process. The live integration server emitted no runtime deprecation messages during the checks. The app remains available locally for review on port 8503.

## Merge after review

Run from the clean integration checkout. A fast-forward merge ensures any newer upstream work is handled explicitly.

```powershell
git fetch origin main
git switch main
git merge --ff-only origin/main
git merge --ff-only integrate/ui-into-main
```

## Roll back after a fast-forward merge

From a clean checkout of the latest `main`, create a rollback branch and reverse only the integration commits, newest first. The tag `pre-ui-integration` marks the pre-release tree.

```powershell
git switch -c rollback/ui-integration main
$integrationCommits = @(git rev-list --topo-order pre-ui-integration..integrate/ui-into-main)
git revert --no-commit $integrationCommits
git commit -m "Revert RiskLens UI integration"
```

Review and merge the rollback branch as a normal change. If the release was integrated using a merge commit, use `git revert -m 1 <merge-commit>` from the rollback branch.
