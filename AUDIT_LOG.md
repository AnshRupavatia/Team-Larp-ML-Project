# Final audit log

**Scope** Team Larp’s Topic 5 submission, checked against the two PDFs and the expanded final-audit request on 30 November 2026. The local audit branch is `review/final-audit`, based on restructuring commit `52d4eae`. The tracked pre-audit snapshot is available locally as `backup/pre-audit-52d4eae.zip`. Original models and earlier aggregate evidence remain available as separate runs.

## Part 0 · Discovery and inventory

| Area | Files inspected or verified |
| --- | --- |
| Course source and earlier documentation | `docs/rubric/ML_project.pdf`, `docs/rubric/Topic5_Loan_Default_Prediction.pdf`, `README.md`, `RESTRUCTURE_PLAN.md`, `docs/REPRODUCTION.md`, `docs/demo_viva.md`, `docs/figures_for_report/README.md`, both data README files, `models/README.md`, `archive/IMPLEMENTATION_PLAN.md`, `archive/REMAINING_TASKS.md`, `archive/requirements-evaluation.txt`. |
| Notebooks and setup | `notebooks/.gitkeep`, no notebooks or cells to rerun. `pyproject.toml`, `Makefile`, `requirements.txt`, `.gitignore` define setup, scripts and artifacts. |
| Data | Original `application_train.csv.zip`, local `data/raw/application_train.csv`, `data/processed/primary/` and audited split outputs. Each local processed cohort has `train_borrowers.csv`, `validation_borrowers.csv`, `test_borrowers.csv`, `split_manifest.csv`, `audit_summary.json`, and feature decisions where exported. `tests/fixtures/synthetic_loans.csv` supports the tests. |
| Original package | `src/models.py` compatibility module, `src/loan_default/{config,data,features,preprocessing,models,train,score,evaluate,cost_sensitive,utils}.py`, `analysis/{eda,efficiency,errors,review_evidence,slices,visualization}.py` and package initializers. |
| Original scripts and UI | `scripts/run_app.py`, `scripts/run_demo.ps1`, `scripts/run_evaluation.py`, `scripts/archive_generated.py`, `app/app.py`, `app/__init__.py`, `app/assets/.gitkeep`. |
| Original local model run | `models/primary/models/` contains seven fitted joblib pipelines (PCA logistic, logistic reference, decision tree, random forest, AdaBoost, Gradient Boosting, XGBoost). Companion schema, metadata, policy/slice rules, predictions, efficiency and evaluation exports. |
| Original reports and figures | `results/results.md`, `results/risk_memo.md`. EDA charts `categorical_default_rates.png`, `class_balance.png`, `feature_distributions.png`, `missingness_by_class.png`. Evaluation charts `efficiency.png`, `precision_recall.png`, `roc.png`, `score_bands.png`. Metrics and earlier analysis tables under `results/metrics/` and `results/tables/`. |
| Final audit additions | `audit_train.py`, `audit_evaluate.py`, `analysis/audit_diagnostics.py`, `analysis/audit_policies.py`, `scripts/check_audited_ui.py`, `scripts/export_report.py`, `requirements-report.txt`, `models/audited/`, and `results/audited/`. The report and decision memo live under `docs/report/`. |

## Parts 1–5 · Issues and fixes

The earlier benchmark had work in B (ROC, PR and score bands), C (fit time, inference and size), and E (error slices and case review), plus an initial threshold study. The final report declares B, C and E and extends each across all nine pipelines.

| Finding | Correction and evidence |
| --- | --- |
| Original “borrower” terminology could imply verified unique people. | Recorded exactly 307,511 unique application keys across the source and 120,000 in the cohort. Documented TA approval and the lack of a person-level key. [Dataset accounting](results/audited/tables/run_summary.json) · [Report §2](docs/report/REPORT.md#2-problem-statement-and-dataset) |
| Some exclusions had generic rationale and a full-cohort all-missing check could inspect the holdout. | Kept six timing exclusions, built a per-column ledger with application snapshot rationale, moved fitted-column eligibility behind the split. [Cohort preparation](src/loan_default/data.py#L320) · [Feature ledger](results/audited/tables/feature_decisions.csv) |
| Existing missingness analysis and numeric indicators did not cover every modeled field under the audited setup. | Enabled numeric missing indicators for each feature observed missing during that fit. Verified all 56 generated indicators against the final input schema. Exported missingness, numeric summaries and categorical counts from training. [Preprocessor](src/loan_default/preprocessing.py#L23) · [Training missingness](results/audited/figures/eda/missingness_summary.csv) |
| Original run covered seven models with fixed settings and three boosters. | Added deterministic LightGBM and CatBoost, seven CV searches using two candidates each, fixed logistic comparison, and a full 84,000-row refit. [Audit search](src/loan_default/audit_train.py#L33) · [Grid scores](results/audited/tables/cv_search.csv) |
| Original evaluation lacked balanced accuracy, MCC, log loss and Brier parity across the requested model suite. | Added all metrics, label/ID checks, common-threshold enforcement and support for the full audited suite. Positive scoring indexes the fitted positive class explicitly. [Evaluator](src/loan_default/evaluate.py#L17) · [Positive scoring](src/loan_default/models.py#L250) |
| The first LightGBM run produced a feature-name warning for an ordered numeric array. | Verified the pipeline supplies an ordered array on both fit and score. Scoped the warning filter to LightGBM probability scoring and routed warm-up/timing through the same scorer. The first two training logs predate some of this warning cleanup. [Probability scorer](src/loan_default/models.py#L250) · [Warm timing](src/loan_default/train.py#L39) |
| Original plots and metrics lacked a full PCA projection, side-by-side calibration, complete model histograms and complexity/memory evidence. | Added training plots and all-model prediction panels, variance and tree rules, resource measures and related interpretations. [Diagnostics](src/loan_default/analysis/audit_diagnostics.py) · [Report §§7–11](docs/report/REPORT.md#7-analysis-b--feature-relationships-and-separation) |
| Errors compared only at 0.50 hide meaningful differences. | Preserved the common cutoff and fixed each model’s separate diagnostic cutoff at the validation 80th percentile. Added FP/FN profiles, slices with counts, pairwise error overlap and aggregate extreme-miss evidence. [Evaluation order](src/loan_default/audit_evaluate.py#L94) · [Review metrics](results/audited/tables/review_capacity_metrics.csv) |
| Earlier policy analysis used fewer ratios and a smaller policy/model matrix. | Expanded to five ratios × four policies × nine models, selected exact thresholds on validation, and added the memo and sensitivity figure. [Policy analysis](src/loan_default/analysis/audit_policies.py) · [Policy table](results/audited/tables/policies.csv) |
| Earlier score bands left calibration, SHAP and income policy differences untested. | Fit sigmoid and isotonic mappings on validation. Verified XGBoost TreeSHAP additivity on 250 test rows. Added income-band rates with sample counts for each 10:1 policy. [Calibration](results/audited/tables/calibration.csv) · [TreeSHAP](results/audited/tables/xgboost_shap.csv) · [Income errors](results/audited/tables/income_policy_errors.csv) |
| App lacked editable fields, dynamic thresholds, live model comparison, local explanations and visual evaluation panels. | Reused the schema, CSV parser and saved-joblib loading. Added editable application inputs, raw score and risk flags, validation cost, first-row model comparison and explanation, ROC/confusion panel and CSV evidence. [UI](app/app.py#L154) |
| Initial browser script could download the previous one-row result while a CSV upload was still processing. | Added the scored row count to the UI and waited for the two-row result before downloading. Verified downloaded scores and flags with direct XGBoost inference. [Browser QA](scripts/check_audited_ui.py) |
| Report source and exports were absent. First PDF draft overflowed onto 30 pages. | Added the report, figures, cover and appendices. Tuned the export for A4 pagination, compact table styles and verified image embedding. [Report exporter](scripts/export_report.py) · [Final PDF](docs/report/REPORT.pdf) |
| Earlier evidence and setup commands were easy to mistake for current results. | Kept both paths usable and updated the README with the paths and commands for the audited run. [Reproduction](README.md#reproduce-the-final-run) |

## Part 6 · Verification

| Check | Evidence |
| --- | --- |
| Environment | Fresh Windows Python 3.12 venv, exact runtime requirements installed from `requirements.txt` with editable package and test extra. `pip check` returned no broken requirements. |
| Raw to results | Completed two real nine-model runs, including raw load, split export, training-only CV, 84,000-row refit, validation freeze, 18,000-row holdout and aggregate plots. The second used fresh dependencies and separate local output directories. |
| Run parity | Both split manifests matched byte for byte. Each of the validation and test exports had 162,000 matched model/application rows. Maximum score delta was 5.55 × 10⁻¹⁷. All 16 CV rows, 9 validation and 9 test rows, 180 policy rows, 27 calibration rows and 9 capacity metrics rows matched within 10⁻¹¹. |
| Serialization | The existing train-time reload check yielded a maximum difference below 10⁻¹⁶. Browser downloads were tested against direct inference on the saved XGBoost pipeline. |
| Tests | `python -m pytest -q` in the fresh environment. 22 tests and four subtests passed. After the schema metadata correction, the training, preprocessing and UI subset passed all 11 tests and four subtests. |
| Actual UI | The exact README launcher returned a healthy Streamlit endpoint. Browser QA passed on both audited bundles. Covered controls, a blank editable field, all-model comparison, TreeSHAP, valid two-row upload/download, ROC/confusion panel and malformed-CSV feedback. The clean-run check verified that changing the cutoff updates flags without changing the raw scores. [Screenshot sequence](docs/report/REPORT.md#16-user-interface--single-application) |
| Report exports | The PDF and Microsoft Word layout each paginate to 24 A4 pages. Both contain all 25 figures. The Word archive, report links, and selected numbers in the printed PDF passed verification. |
| Data and code hygiene | Published audited evidence consists of aggregate application data and example-input screenshots. Raw source, record-level split and prediction files, and model artifacts are gitignored. No credential-pattern matches in the reviewed project source and documentation scan. Source paths are repository-relative. |

## Manual TODO

1. Fill the four roll numbers on the report cover and in the contribution table, then regenerate PDF and DOCX using the README commands.
2. Each member should verify their contribution row with genuine commits or PRs. Keep the TA’s application-level dataset approval with submission notes.
3. Spot-check the submission’s reported numbers against the aggregate CSVs, rehearse the full demo and answer the viva individually. Screenshots have been captured.
4. Submit the verified report and repository using the course’s submission process.
