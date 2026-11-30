# Course compliance matrix

**Basis** [ML project marking scheme](docs/rubric/ML_project.pdf), [Topic 5 brief](docs/rubric/Topic5_Loan_Default_Prediction.pdf), and the expanded final-audit instructions. The official rubric allocates 15 marks to the project and five to the individual viva. Status indicates evidence coverage. Grading is the TA’s decision.

## Topic 5 dataset and leakage

| Requirement | Status | Evidence and qualification |
| --- | --- | --- |
| Genuine lender and real data | PASS | Home Credit’s labeled competition file, 307,511 records. [Report §2](docs/report/REPORT.md#2-problem-statement-and-dataset) |
| At least 100,000 rows and 50 features | PASS | 120,000 applications, 120 raw predictors, 114 retained predictors. [Run summary](results/audited/tables/run_summary.json) |
| One row per borrower | PASS with TA-approved interpretation | Unique `SK_ID_CURR` across all 307,511 original applications and the 120,000-row cohort. There is no person-level key. The team should retain the TA’s approval for the application-key interpretation. [Report §2](docs/report/REPORT.md#2-problem-statement-and-dataset) |
| No synthetic primary benchmark | PASS | Real primary input has the recorded SHA-256. The synthetic fixture is reserved for tests. [Data guide](data/README_DATA.md) |
| Representative subset and compute justification | PASS | Stratified 120,000-row seed-42 sample to preserve rare-label prevalence, 8.0725% vs 8.0729%. [Report §2](docs/report/REPORT.md#2-problem-statement-and-dataset) |
| Defined outcome, unresolved records handled | PASS | Home Credit binary late-payment difficulty label. Lending Club status categories are not in this file. Zero unresolved source labels. [Run summary](results/audited/tables/run_summary.json) |
| Audit every raw field and remove leakage | PASS | 122-row per-feature ledger with ID, label and six timing exclusions. No auxiliary repayment tables. [Feature audit](results/audited/tables/feature_decisions.csv) |
| Check derived features, origination dates and suspicious scores | PASS | Fitted features are encoded values, missing flags and PCA. No absolute application timestamps in this source. Peak test AUC 0.6807. [Report §4](docs/report/REPORT.md#4-leakage-identification-and-handling) |
| Split before fitted preprocessing | PASS | Deterministic cleaning and stratification, training profile check, per-fold pipeline fitting, separate validation and holdout. [Data pipeline](src/loan_default/data.py) · [Audit trainer](src/loan_default/audit_train.py) |
| Informative missingness and extreme missingness | PASS | Median and indicator treatment, categorical missing token, class-conditional per-feature missingness. Housing attributes examined at up to about 70% missing. [Missingness table](results/audited/figures/eda/missingness_summary.csv) |

## EDA and preprocessing · 2 marks

| Requirement | Status | Evidence |
| --- | --- | --- |
| Understand shape, data types, class balance and summary statistics | PASS | [Run summary](results/audited/tables/run_summary.json) · [Numeric summary](results/audited/tables/numeric_summary.csv) · [Categorical counts](results/audited/tables/categorical_summary.csv) |
| Identify predictors, outcomes and exclusions | PASS | [Feature ledger](results/audited/tables/feature_decisions.csv) · [Report §§2–4](docs/report/REPORT.md#2-problem-statement-and-dataset) |
| Analyze missingness and justify treatment | PASS | [Missingness chart](results/audited/figures/eda/missingness_by_class.png) · [Missingness table](results/audited/figures/eda/missingness_summary.csv) |
| Handle duplicates, sentinels, types, date availability and outliers | PASS | Unique IDs, documented employment and category sentinels, source numeric types retained, reproducible handling and justification of extreme income. [Report §3](docs/report/REPORT.md#3-exploratory-data-analysis-and-preprocessing) |
| Encode, scale and handle imbalance on training partitions | PASS | Training-fitted ColumnTransformer, scaled logistic/PCA inputs and common unscaled tree representation. Stratification, AP and validation-only threshold experiments address imbalance while retaining observed class proportions. [Preprocessing](src/loan_default/preprocessing.py) · [Audit trainer](src/loan_default/audit_train.py) |
| Apply frozen preprocessing on validation/test | PASS | Shared split manifest and independent saved pipeline scorer. [Scoring](src/loan_default/score.py) |

## Model benchmarking · 5 marks

| Requirement | Status | Evidence |
| --- | --- | --- |
| PCA (1) and comparable baseline | PASS | Same logistic pair with and without PCA. 69 of 265 encoded dimensions retained, 95.10% variance. [Variance plot](results/audited/figures/pca_variance.png) |
| Decision Tree (1), CV & visualization/rules | PASS | Depth and leaf size candidates, selected depth 6 and minimum leaf 40. [Fold results](results/audited/tables/cv_search.csv) · [Tree rules](results/audited/tables/decision_tree_rules.txt) |
| Random Forest (1), CV & evaluation | PASS | Depth and ensemble-size candidates, selected depth 8 and 60 trees. [Fold results](results/audited/tables/cv_search.csv) |
| All five requested boosting types (2) | PASS | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost. Each uses two joint configurations over three stratified training-only folds. [Fold results](results/audited/tables/cv_search.csv) |
| Common cohort and comparable preprocessing | PASS | Same predictors and row memberships, numeric scaling where required by the logistic comparison. [Trainer](src/loan_default/audit_train.py) · [Audit evaluator](src/loan_default/audit_evaluate.py) |
| ROC AUC, AP, precision, recall, F1, balanced accuracy, MCC, confusion, Brier/log loss | PASS | All nine at shared threshold 0.50, with undefined precision preserved as missing. Operating details also available at validation-frozen review cutoffs. [Test metrics](results/audited/tables/test_metrics.csv) · [Review-capacity metrics](results/audited/tables/review_capacity_metrics.csv) |
| CV mean and SD, findings and trade-offs | PASS | [CV results](results/audited/tables/cv_search.csv) · [Report §§5–6](docs/report/REPORT.md#5-methodology-and-model-selection) |

## Declared analyses B, C and E · 6 marks

| Requirement | Status | Evidence |
| --- | --- | --- |
| B · Training class distributions and class-conditional distributions | PASS | [Class balance](results/audited/figures/eda/class_balance.png) · [Distributions](results/audited/figures/eda/feature_distributions.png) |
| B · Correlations and PCA projection | PASS | [Heatmap](results/audited/figures/correlation.png) · [Projection](results/audited/figures/pca_projection.png) |
| B · All-model ROC, PR, score histograms and confusion matrices | PASS | [ROC](results/audited/figures/roc.png) · [PR](results/audited/figures/precision_recall.png) · [Histograms](results/audited/figures/score_histograms.png) · [Confusion](results/audited/figures/confusion_matrices.png) |
| B · Calibration curves and explanation | PASS | [All-model reliability](results/audited/figures/calibration.png) · [Report §§7–10](docs/report/REPORT.md#7-analysis-b--feature-relationships-and-separation) |
| C · Training time, warm inference time, saved size, complexity and memory | PASS | Fit seconds, ms per 1,000 predictions, MiB, trees/nodes or classifier coefficients, and sampled process RSS for all nine. [Resource table](results/audited/tables/efficiency.csv) |
| C · Performance/cost trade-off | PASS | [AUC versus fit time](results/audited/figures/efficiency.png) · [Resource panels](results/audited/figures/efficiency_resources.png) · [Report §11](docs/report/REPORT.md#11-analysis-c--model-efficiency) |
| E · All-model FP/FN and segment errors | PASS | Income, tenure, contract type, income type and education. Unavailable or ambiguous lending-specific segments are documented. [Segment metrics](results/audited/tables/slice_errors.csv) · [Income segment plot](results/audited/figures/income_segment_errors.png) |
| E · Error overlap, disagreement, confident errors and reasoning | PASS | Identical observations and validation-frozen review cutoffs. Extreme errors published in aggregate. [Error overlap](results/audited/figures/error_overlap.png) · [Disagreement table](results/audited/tables/model_disagreement.csv) · [Error profiles](results/audited/tables/confident_error_cohorts.csv) · [Report §§12–13](docs/report/REPORT.md#12-analysis-e--error-profiles-and-review-capacity) |
| Additional options A, D, F | Optional | Earlier timing ablation retained. CV variability and XGBoost SHAP are supplemental evidence. The full graded analyses are B, C and E. |

## Integrated UI · 2 marks

| Requirement | Status | Evidence |
| --- | --- | --- |
| Runnable Streamlit using saved pipeline | PASS | [App entry point](app/app.py) · [Actual browser check](scripts/check_audited_ui.py) |
| Input defaults, validation, missingness and score/decision/risk | PASS | [Controls](results/audited/figures/ui_controls.png) · [Malformed CSV validation](results/audited/figures/ui_validation.png) |
| Model selection and live comparison | PASS | Nine models and shared-input first-row comparison. [Scored example](results/audited/figures/ui_explanation.png) |
| Benchmark, ROC/confusion, thresholds and local explanations | PASS | Test table, aggregate plots, threshold slider, XGBoost TreeSHAP and one-at-a-time score sensitivity for other models. [Metrics](results/audited/figures/ui_metrics.png) · [Scored example](results/audited/figures/ui_explanation.png) |
| Batch upload, download and illustrative threshold cost | PASS | Direct XGBoost parity verified against downloaded two-row CSV. Slider estimates cost from validation; precise frozen cutoffs are exported separately. [Batch screen](results/audited/figures/ui_batch.png) · [Controls](results/audited/figures/ui_controls.png) |
| Launch and reproduce | PASS | [README commands](README.md#reproduce-the-final-run) · [Browser test](scripts/check_audited_ui.py) |

## Optional extensions and viva

| Requirement | Status | Evidence |
| --- | --- | --- |
| Cost ratio, threshold, four policies, ratio sensitivity and memo | PASS | Validation freezes thresholds across all nine models and five ratios. [Policy table](results/audited/tables/policies.csv) · [Sensitivity plot](results/audited/figures/cost_sensitivity.png) · [Risk memo](docs/report/HEAD_OF_RISK.md) |
| Calibration and calibration curves | PASS | Validation-fit sigmoid and isotonic, assessed on the holdout. [Calibration table](results/audited/tables/calibration.csv) |
| Explainability | PASS | XGBoost TreeSHAP aggregate, sample-level additivity check and example-row UI. [SHAP results](results/audited/tables/xgboost_shap.csv) |
| Feasible fairness screen | PASS | Income subgroup diagnostics with denominators at 10:1. Evidence is limited to group error screening. [Income comparison](results/audited/tables/income_policy_errors.csv) |
| Cross-lender generalizability | Optional, deferred | An alternative source must meet the scale and identifier criteria, provide a comparable outcome and permit documented feature-time alignment. [Report discussion](docs/report/REPORT.md#18-discussion-and-conclusion) |
| Team of four and viva preparation | PASS | Four named members, 40+ questions, cheat sheet and contribution template. [Viva prep](VIVA_PREP.md) |
| Individual viva and signed contribution records | PARTIAL · manual | Git history supplies the contribution evidence. Each member must confirm their roll number and work, rehearse the full workflow, and answer the TA’s questions. |

## Submission deliverables

| Requirement | Status | Evidence |
| --- | --- | --- |
| Reproducible source and dependencies | PASS | [Pinned runtime](requirements.txt) · [Audit log](AUDIT_LOG.md) · [README](README.md) |
| Technical report with actual results | PASS | [Markdown](docs/report/REPORT.md) · [DOCX](docs/report/REPORT.docx) · [PDF](docs/report/REPORT.pdf) |
| Cover details | PARTIAL · manual | The cover lists all four members. Add the roll numbers in the report source and regenerate the two exports. |
