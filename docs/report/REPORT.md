# Predicting Loan Defaults

**Topic 5 · Machine Learning Course Project**

**Team Larp**

Final technical report · 30 November 2026

Utkarsh Rastogi · Roll number - BT2024119

Vraj Vashi · Roll number - BT2024062

Ansh Rupavatia · Roll number - IMT2024057

Kabir Ahuja · Roll number - BT2024004

**Dataset** Home Credit Default Risk

**Declared analyses** B · Data and Prediction Visualization, C · Model Efficiency, E · Error Analysis

**GitHub repository** [github.com/AnshRupavatia/Team-Larp-ML-Project](https://github.com/AnshRupavatia/Team-Larp-ML-Project)

## Contents

- [1. Abstract](#1-abstract)
- [2. Problem statement and dataset](#2-problem-statement-and-dataset)
- [3. Exploratory data analysis and preprocessing](#3-exploratory-data-analysis-and-preprocessing)
- [4. Leakage identification and handling](#4-leakage-identification-and-handling)
- [5. Methodology and model selection](#5-methodology-and-model-selection)
- [6. Model benchmark on the held-out cohort](#6-model-benchmark-on-the-held-out-cohort)
- [7. Analysis B · Feature relationships and separation](#7-analysis-b--feature-relationships-and-separation)
- [8. Analysis B · Categorical rates and PCA projection](#8-analysis-b--categorical-rates-and-pca-projection)
- [9. Analysis B · Comparative model ranking](#9-analysis-b--comparative-model-ranking)
- [10. Analysis B · Comparative score behaviour](#10-analysis-b--comparative-score-behaviour)
- [11. Analysis C · Model efficiency](#11-analysis-c--model-efficiency)
- [12. Analysis E · Error profiles and review capacity](#12-analysis-e--error-profiles-and-review-capacity)
- [13. Analysis E · Segment patterns and extreme errors](#13-analysis-e--segment-patterns-and-extreme-errors)
- [14. Cost-sensitive lending](#14-cost-sensitive-lending)
- [15. Calibration, explainability and fairness](#15-calibration-explainability-and-fairness)
- [16. RiskLens · Application scoring](#16-risklens--application-scoring)
- [17. RiskLens · Evaluation views](#17-risklens--evaluation-views)
- [17A. RiskLens · Policy, explanations and methods](#17a-risklens--policy-explanations-and-methods)
- [18. Discussion and conclusion](#18-discussion-and-conclusion)
- [19. References](#19-references)
- [Appendix A · Hyperparameters and rules](#appendix-a--hyperparameters-and-rules)
- [Appendix B · Requirements coverage and reproduction](#appendix-b--requirements-coverage-and-reproduction)
- [Appendix C · Memo to the Head of Risk](#appendix-c--memo-to-the-head-of-risk)
- [Appendix D · Additional benchmark figures](#appendix-d--additional-benchmark-figures)

## 1. Abstract

Credit screening requires ranking rare adverse outcomes and making explicit trade-offs between missed risk and unnecessary flags. We benchmarked nine pipelines on a stratified cohort of 120,000 applications from Home Credit’s public competition data. Six inputs with uncertain availability at decision time were excluded, leaving 114 source predictors. Imputation, categorical encoding and principal component analysis were fitted within the training partitions. A bounded stratified cross-validation search tuned the decision tree, random forest and five boosting methods. Plain logistic regression led on validation ROC AUC at 0.6683. LightGBM led the held-out ranking at 0.6807 ROC AUC and 0.1642 average precision, against an adverse prevalence of 0.0807. All models missed every observed adverse case at a 0.50 cutoff. In a 10:1 illustrative cost scenario, the validation-selected logistic model’s frozen threshold of 0.0961 reduced simulated test cost from 807.2 to 627.7 units per 1,000 applications. Visual, efficiency and error analyses cover all models. We also evaluated calibration, screened for error differences across income bands, and integrated the saved pipelines in a Streamlit application. The anonymized timing and application identifiers limit conclusions about future cohorts and repeated applicants.

## 2. Problem statement and dataset

The task is to estimate and rank the risk of payment difficulties for an application supplied to a lender. Ranking is useful when lenders have limited capacity to investigate flagged applications. An operating cutoff can be set separately to reflect costs, review capacity and governance constraints.

We used Home Credit’s labeled `application_train.csv` from Kaggle. `TARGET=1` indicates that at least one of the first Y installments was paid more than X days late, with X and Y undisclosed. `TARGET=0` covers all other cases according to the source. The file has no Lending Club status fields such as Current, In Grace Period or Late, so the source binary outcome is used directly. The model also inherits the outcome availability and selection of the published lender cohort. [Home Credit competition data](https://www.kaggle.com/competitions/home-credit-default-risk/data)

**Table 1. Cohort accounting and denominator**

| Partition | Applications | Adverse | Adverse rate |
| --- | ---: | ---: | ---: |
| Raw source | 307,511 | 24,825 | 8.073% |
| Retained cohort | 120,000 | 9,687 | 8.073% |
| Training | 84,000 | 6,781 | 8.073% |
| Validation | 18,000 | 1,453 | 8.072% |
| Holdout | 18,000 | 1,453 | 8.072% |

The raw schema contains 122 columns, including 120 predictors, one application key and one label. There were zero missing or repeated application IDs and zero unresolved outcomes. The TA approved use of unique application records for Topic 5. The source key `SK_ID_CURR` cannot link multiple applications from the same person. The seed-42 stratified subset retains the rare class rate while reducing the cost of fitting several dense-encoded pipelines. As representativeness checks, median income was 147,375 in the sample and 147,150 in the source. Cash loans made up 90.50% of the sample and 90.48% of the source. Other distributions remain subject to sampling variation.

## 3. Exploratory data analysis and preprocessing

The 114 retained inputs comprise 98 numeric and 16 categorical variables. Training income had a median of 148,500, a 75th percentile of 202,500 and a maximum of 117 million in the anonymized source units. Because the extreme value could not be adjudicated from the source, the pipeline retained it. Median imputation and EDA plots with percentile-limited ranges reduce the influence of extremes on the imputation and presentation. Standardization can remain sensitive to extremes, which matters for PCA and the logistic models.

Deterministic source cleanup normalizes null-like strings, treats `XNA` as missing, and maps the anomalous employment-days code `365243` to missing. Valid negative values represent dates relative to the application and are preserved. The selected numeric fields are already numeric in the source. The labeled Home Credit table does not contain percent strings, Lending Club employment-tenure strings or an absolute application date. The pipeline preserves useful missingness through numeric indicators learned on each fit and a categorical missing-value token. The three `COMMONAREA_*` fields were each 69.8% missing overall, compared with 73.9% for the adverse class and 69.4% for the other class. This difference supports examining missingness as a potential source of signal. There were no all-missing training predictors among the eligible 114.

Training-fitted median imputation and bounded one-hot encoding (up to 25 categories per field) were shared by all models. Only the logistic pair standardized numeric columns and their numeric missingness indicators. Tree and booster pipelines used unscaled inputs with the same imputation and encoding. The benchmark retained the observed class balance and used stratified splits, ranking metrics, and a separate validation-frozen policy for class decisions. The class distribution and missing-value profiles are in Figures 1–2.

![Figure 1. Training target counts show the minority class at 8.07%.](../../results/audited/figures/eda/class_balance.png)

![Figure 2. Training missingness by class for the most incomplete retained fields.](../../results/audited/figures/eda/missingness_by_class.png)

## 4. Leakage identification and handling

The prediction point is a completed application before a lending decision. Application-relative variables and historical bureau inquiry counts were treated as already available. Social-circle default counts describe historical defaults by surrounding contacts, with snapshot availability assumed. The feature ledger records each retained or excluded raw column with its timing rationale. Production use would need the original timestamps, provenance and end-to-end controls for these attributes.

**Table 2. Exclusions from model inputs and their rationale**

| Field | Rationale |
| --- | --- |
| SK_ID_CURR | Application identity. Used solely for alignment, uniqueness and split verification. |
| TARGET | Observed outcome. Used solely as a supervised label. |
| AMT_CREDIT | Source does not distinguish requested and approved values clearly enough for the benchmark. |
| AMT_ANNUITY | Scheduled amount may reflect final loan terms. The recorded timing is unverified. |
| AMT_GOODS_PRICE | Timing relative to the final offer could not be verified. |
| EXT_SOURCE_1 | External risk score retrieval stage and timestamp were unavailable. |
| EXT_SOURCE_2 | External risk score retrieval stage and timestamp were unavailable. |
| EXT_SOURCE_3 | External risk score retrieval stage and timestamp were unavailable. |

The source application table has no own-loan payment totals, recoveries, collections, balances, settlement, hardship, payment-plan or last/next-payment fields. It also has no Lending Club grade, subgrade, interest rate or issue date. A lender-assigned price or grade can be appropriate when it is provably available at the intended prediction point. It can otherwise capture the prior decision or a later step. This benchmark excludes the six ambiguous fields and avoids auxiliary performance tables entirely. There are no target-encoded or outcome-derived features.

Split assignment precedes training-profile checks and all fitted transformations. Hyperparameter selection uses stratified training folds and a fresh complete pipeline in each fold. The source has no absolute application timestamp, so the 70/15/15 random split is stratified by label. This setup supports in-cohort evaluation. A new out-of-time cohort would be needed to measure temporal generalization. The greatest final test ROC AUC was 0.6807, which offers no obvious score-based leakage warning. The per-field timing check and prior timing comparison provide the stronger evidence. [Final feature ledger](../../results/audited/tables/feature_decisions.csv) · [Earlier six-field timing check](../../results/tables/timing_sensitivity.csv)

## 5. Methodology and model selection

**Table 3. Benchmark methods and fixed design choices**

| Method | How it learns | Fixed design |
| --- | --- | --- |
| Logistic regression | Linear log-odds with regularization. | Scaled numeric features. Same classifier settings in both logistic runs. |
| PCA + logistic | Orthogonal variance-preserving rotation and truncation before logistic regression. | Full SVD, retain at least 95% of training variance. |
| Decision tree | Greedy data partitioning with leaf outcome proportions. | Bound depth and minimum leaf count. |
| Random forest | Averages trees fitted to bootstrap samples and feature subsets. | Minimum leaf size 5, two worker threads. |
| AdaBoost | Sequentially emphasizes misclassified examples. | Depth-two base trees. |
| Gradient Boosting | Fits trees to improve the current model’s loss. | Learning rate 0.1, row subsample 0.8. |
| XGBoost | Regularized gradient boosting with first- and second-order loss information. | Learning rate 0.1, row and column subsamples 0.8. |
| LightGBM | Histogram-based boosting with leaf-wise splitting. | Deterministic CPU, column-wise histogram construction. |
| CatBoost | Gradient-boosted decision trees with symmetric trees by default. | Common encoded inputs, two CPU threads. |

We stratified a 6,000-row training-only sample into three shuffled folds. The tree, forest and each booster had two joint configurations. The higher mean fold ROC AUC won, after which the selected pipeline was refitted on all 84,000 training rows. The logistic pair used the same fixed classifier configuration to isolate the PCA design choice. Appendix A lists the candidates and observed fold variability. Selection under the bounded search favors the better candidate from that grid. It leaves broader hyperparameter exploration and more stable performance estimation to future work.

The PCA pair shares its raw features, imputation, encoding, scaling and classifier settings. The PCA transformer retained 69 of 265 encoded dimensions with 95.10% cumulative explained variance. Figure 3 documents the retention rule. Explained variance measures variation in the input and can preserve information irrelevant to outcomes.

![Figure 3. Cumulative training variance and the PCA retention target at 95%.](../../results/audited/figures/pca_variance.png)

## 6. Model benchmark on the held-out cohort

**Table 4. All-model held-out benchmark**

AP is average precision (summary of the PR curve), with an 0.0807 no-skill reference. Values are rounded. The validation ranking determined the primary model before the held-out score export.

| Model | Validation AUC | Test AUC | Test AP | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA + logistic | 0.6622 | 0.6764 | 0.1608 | 0.07167 | 0.26581 |
| Decision tree | 0.6244 | 0.6353 | 0.1295 | 0.07286 | 0.27790 |
| Random forest | 0.6643 | 0.6665 | 0.1610 | 0.07247 | 0.26982 |
| AdaBoost | 0.6606 | 0.6719 | 0.1538 | 0.08668 | 0.32780 |
| Gradient Boosting | 0.6671 | 0.6788 | 0.1605 | 0.07177 | 0.26589 |
| XGBoost | 0.6656 | 0.6756 | 0.1604 | 0.07194 | 0.26682 |
| Logistic regression | **0.6683** | 0.6759 | 0.1589 | 0.07170 | 0.26579 |
| LightGBM | 0.6676 | **0.6807** | **0.1642** | **0.07160** | **0.26521** |
| CatBoost | 0.6658 | 0.6784 | 0.1597 | 0.07208 | 0.26763 |

**Table 5. Fixed threshold 0.50 operating metrics and confusion counts**

| Model | Precision | Recall | F1 | Bal. acc. | MCC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA + logistic | 0 | 0 | 0 | 0.500 | −0.0022 | 16,546 | 1 | 1,453 | 0 |
| Decision tree | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| Random forest | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| AdaBoost | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| Gradient Boosting | 0 | 0 | 0 | 0.500 | −0.0022 | 16,546 | 1 | 1,453 | 0 |
| XGBoost | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| Logistic regression | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| LightGBM | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |
| CatBoost | N/A | 0 | 0 | 0.500 | 0 | 16,547 | 0 | 1,453 | 0 |

Precision is undefined without positive predictions. Balanced accuracy averages sensitivity and specificity. The all-negative baseline would show 91.93% accuracy and still miss every adverse case. LightGBM ranked best on this test sample, with a 0.0047 ROC AUC lead over the validation-selected logistic baseline. That small gap on one held-out cohort does not establish a population-level advantage. PCA improved test AP slightly and reduced validation AUC by 0.0062 relative to its logistic pair. [Full precision metrics](../../results/audited/tables/test_metrics.csv)

## 7. Analysis B · Feature relationships and separation

Figures 4–5 expose heterogeneity in the training observations. Income and age distributions overlap across outcome classes. The correlation heatmap separates relationships among inputs from their bivariate relationships with the label. Association in these views neither proves an independent predictor effect nor establishes its direction under a multivariate model.

![Figure 4. Training income and age distributions by observed outcome.](../../results/audited/figures/eda/feature_distributions.png)

![Figure 5. Pearson correlations among selected training inputs and the target.](../../results/audited/figures/correlation.png)

## 8. Analysis B · Categorical rates and PCA projection

Figure 6 shows that the training adverse rate differs across recorded education categories. Small categories warrant caution. Figure 7 shows substantial class overlap on the first two training-fitted components. The first two axes maximize input variance, so a visually mixed projection can coexist with useful ranking by the full 69-component pipeline.

![Figure 6. Observed training adverse rates by education category.](../../results/audited/figures/eda/categorical_default_rates.png)

![Figure 7. Seeded training sample projected onto the first two principal components.](../../results/audited/figures/pca_projection.png)

## 9. Analysis B · Comparative model ranking

Figure 8 compares ranking across all nine model families. Figure 9 reveals low precision at high recall, consistent with rare adverse outcomes and substantial overlap among the score distributions. At the test lead, LightGBM AP is about 2.03 times the prevalence baseline. Choice of model and choice of operating point remain separate decisions.

![Figure 8. All-model held-out ROC curves, including the no-skill diagonal.](../../results/audited/figures/roc.png)

![Figure 9. All-model held-out precision–recall curves and prevalence reference.](../../results/audited/figures/precision_recall.png)

## 10. Analysis B · Comparative score behaviour

Figure 10 plots class-normalized held-out score distributions, making overlap visible despite the difference in class size. Figure 11 compares predictions with observed outcomes at the common benchmark cutoff. Seven models classify every test application as class 0, while the other two each flag one non-adverse observation. The score-band plot and calibration comparison retain information discarded by these binary decisions. [All-model score bands](../../results/audited/figures/score_bands.png)

![Figure 10. Held-out score densities separately normalized by observed class.](../../results/audited/figures/score_histograms.png)

![Figure 11. All nine held-out confusion matrices at the shared 0.50 cutoff.](../../results/audited/figures/confusion_matrices.png)

## 11. Analysis C · Model efficiency

All pipelines used a shared two-thread budget. Fit time includes transformations and estimator fitting and excludes model search. Inference reflects median warm execution at a comparable sample size, normalized to 1,000 applications. Serialized size includes the preprocessor and any PCA state. RSS was sampled during warm inference in a shared process, so incremental peak differences reflect process memory and allocator reuse. Sub-millisecond memory events may be missed.

**Table 6. Cost and complexity across the final pipelines**

| Model | Fit s | ms / 1k | MiB | Trees | Nodes / coefficients |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA + logistic | 11.26 | 30.40 | 0.166 | — | 70 coefficients |
| Decision tree | 14.47 | 20.15 | 0.026 | 1 | 111 nodes |
| Random forest | 16.99 | 16.91 | 1.500 | 60 | 19,058 nodes |
| AdaBoost | 121.16 | 47.32 | 0.069 | 50 | 350 nodes |
| Gradient Boosting | 68.18 | 7.86 | 0.104 | 60 | 892 nodes |
| XGBoost | 2.74 | 7.40 | 0.071 | 40 | 598 nodes |
| Logistic regression | 3.44 | 6.96 | 0.023 | — | 266 coefficients |
| LightGBM | 2.59 | 7.87 | 0.095 | 40 | 1,160 nodes |
| CatBoost | 2.76 | 6.92 | 0.048 | 40 | 1,240 nodes |

LightGBM combined the shortest measured fit and highest test AUC on this machine. The logistic reference used the smallest artifact and scored in roughly 7 ms per 1,000. The PCA pipeline has fewer classifier coefficients but stores a projection, which increased size and latency. AdaBoost’s end-to-end fit took over two minutes for moderate ranking quality in this configuration. Timing and incremental process memory can vary by hardware, I/O, concurrent load and library build. The linked resource table gives the memory observations. [Runtime and resource table](../../results/audited/tables/efficiency.csv)

![Figure 12. Held-out ROC AUC versus measured fit time on a log scale.](../../results/audited/figures/efficiency.png)

## 12. Analysis E · Error profiles and review capacity

The 0.50 threshold obscures differences because it misses every observed adverse case. For diagnosis, we froze each score’s validation 80th percentile before accessing the holdout, targeting review of approximately one in five applications. Tied tree scores can expand coverage. Metrics below use distinct validation-frozen cutoffs and common held-out rows.

**Table 7. All-model test errors at the validation review-capacity cutoff**

| Model | Cutoff | TN | FP | FN | TP | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PCA + logistic | 0.1148 | 13,575 | 2,972 | 853 | 600 | 0.168 | 0.413 |
| Decision tree | 0.1241 | 13,322 | 3,225 | 927 | 526 | 0.140 | 0.362 |
| Random forest | 0.1017 | 13,590 | 2,957 | 910 | 543 | 0.155 | 0.374 |
| AdaBoost | 0.2360 | 13,568 | 2,979 | 889 | 564 | 0.159 | 0.388 |
| Gradient Boosting | 0.1104 | 13,666 | 2,881 | 881 | 572 | 0.166 | 0.394 |
| XGBoost | 0.1088 | 13,595 | 2,952 | 895 | 558 | 0.159 | 0.384 |
| Logistic regression | 0.1168 | 13,605 | 2,942 | 862 | 591 | 0.167 | 0.407 |
| LightGBM | 0.1093 | 13,613 | 2,934 | 865 | 588 | 0.167 | 0.405 |
| CatBoost | 0.1073 | 13,603 | 2,944 | 873 | 580 | 0.165 | 0.399 |

PCA + logistic caught the largest number of adverse applications under this review design. The decision tree caught the fewest despite generating the most false positives. Pairwise Jaccard similarity divides shared errors by the union of both models’ errors. Pairwise class-decision disagreement is also exported. Differences can reflect how models combine employment, income, region and other inputs near a cutoff. The study does not establish causes for any individual error.

![Figure 13. Pairwise Jaccard overlap of held-out errors under validation-frozen review cutoffs.](../../results/audited/figures/error_overlap.png)

## 13. Analysis E · Segment patterns and extreme errors

Income bands use the training breakpoints 117,000 and 180,000. Employment tenure bands use approximately 2.80 and 7.07 years, with a separate missing group. Contract type, income type and education segments use the source categories. Lending Club grade, purpose and DTI bands are unavailable. We excluded the recorded credit amount from model features and segment analysis because its timing is uncertain.

Figure 14 shows systematic segment differences across models. The segment CSV includes denominators, class counts and a flag for groups with fewer than 20 observations from either class. False-positive rates compare flagging among non-adverse applications. False-negative rates compare missed cases among adverse applications. Small groups and shifts in risk composition limit comparisons.

For each model and error direction, we profiled all errors by median income and employment tenure. We also aggregated the ten errors farthest from the operating cutoff on each side. A large distance indicates a confident decision relative to that cutoff. It can reflect an uncalibrated score. We publish group summaries to protect applicant records. [Segment metrics](../../results/audited/tables/slice_errors.csv) · [Extreme error cohorts](../../results/audited/tables/confident_error_cohorts.csv)

The logistic false-positive group had median income 135,000 and median observed employment 2.59 years. Its false-negative group had median income 157,500 and tenure 4.74 years. The ten most extreme errors in each direction had median scores of 0.3893 and 0.0110 respectively. Logistic regression and LightGBM disagreed on 9.88% of decisions under the review-capacity design.

![Figure 14. Held-out income-band flagging errors at the review-capacity operating points.](../../results/audited/figures/income_segment_errors.png)

## 14. Cost-sensitive lending

The analysis assigns one unit to a false flag and tests 2, 5, 10, 20 and 50 units for a missed adverse outcome. A 10:1 anchor represents the hypothesis that missed credit risk can be materially more costly than reviewing or declining a creditworthy case. Costs are illustrative. No exposure amounts, recoveries or profit estimates were used. At each ratio the validation search considers every distinct model score plus approving all. It chooses the lowest validation cost, preferring fewer flags in ties. The holdout uses the frozen cutoffs.

**Table 8. Held-out policy comparison for validation-selected logistic regression, 10:1**

| Policy | Cutoff | Approve | FN | FP | Cost / 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Approve all | — | 100.00% | 1,453 | 0 | 807.22 |
| Approve none | 0 | 0.00% | 0 | 16,547 | 919.28 |
| Fixed 0.50 | 0.50 | 100.00% | 1,453 | 0 | 807.22 |
| Validation optimum | 0.0961 | 70.35% | 674 | 4,558 | 627.67 |

The frozen policy saved about 22.2% of simulated cost relative to approving all. It flagged 779 adverse and 4,558 non-adverse cases. At 2:1, the logistic cutoff was 0.3818 and incurred 161.61 test cost units per 1,000, slightly above approving all at 161.44. A validation optimum can lose its advantage on unseen cases. Figure 16 shows that larger miss penalties reduce thresholds and can substantially increase review volumes. [Every model, ratio and policy](../../results/audited/tables/policies.csv)

![Figure 15. Cost curves on validation for all five ratios and all nine models.](../../results/audited/figures/cost_curves.png)

![Figure 16. Sensitivity of validation-optimal thresholds to missed-outcome cost.](../../results/audited/figures/cost_sensitivity.png)

## 15. Calibration, explainability and fairness

Sigmoid and isotonic maps were fitted on validation probabilities. We use eight quantile bins for reliability diagrams and evaluate Brier score and log loss on test. Figure 17 shows that calibration depends on the model. The logistic Brier score was 0.07170 raw, 0.07173 sigmoid and 0.07176 isotonic, favoring the original across those three. AdaBoost improved from 0.08668 raw to 0.07194 sigmoid, with log loss from 0.32780 to 0.26665. LightGBM benefited slightly from sigmoid recalibration. [All-model calibration metrics](../../results/audited/tables/calibration.csv)

Native XGBoost TreeSHAP was computed on 250 seed-42 holdout applications. Per-row contributions plus the bias term reconstruct the raw margin. The three leading encoded features by mean absolute contribution were employment days, age in days, and the higher-education indicator. An impact on the model’s prediction is evidence about the model. It does not identify a causal risk factor. [Aggregated TreeSHAP feature scores](../../results/audited/tables/xgboost_shap.csv)

An optional screen compares income bands under each model’s 10:1 frozen policy. For logistic regression, false-positive rates were 31.2% in the lower band and 21.2% in the upper band, while false-negative rates were 39.5% and 57.9% respectively. These are observed differences under one policy and one lender cohort. The screen does not establish fairness across protected groups. Existing age and gender inputs merit a separate model-governance review, along with possible proxies. [Income policy metrics](../../results/audited/tables/income_policy_errors.csv)

![Figure 17. Holdout reliability diagrams for raw, sigmoid and isotonic scores.](../../results/audited/figures/calibration.png)

![Figure 18. Held-out XGBoost TreeSHAP contributions on the log-odds scale.](../../results/audited/figures/xgboost_shap.png)

## 16. RiskLens · Application scoring

RiskLens is a Streamlit application. A model selection loads the corresponding saved preprocessing and classifier pipeline using a local cache keyed by file path and modification time. Scoring uses the pipeline’s positive-class probability for both single applications and batches. The classification threshold changes the flag without changing that probability. Published benchmark tables are loaded separately from user inputs.

**Overview.** The landing page introduces the problem, source, class balance, and completed benchmark.

![Figure 19. RiskLens overview and benchmark context.](../figures_for_report/ui_overview.png)

**Risk Assessment.** Use the example or edit the application fields, choose a model and threshold, and score. A comparison runs the same application through all available models. The XGBoost explanation gives positive and negative TreeSHAP contributions to the model margin.

![Figure 20. Single-application score, threshold decision and explanation.](../figures_for_report/ui_assessment.png)

**Batch Scoring.** Download a schema-compatible example, upload a CSV, and download scored rows. The pipeline imputes missing optional fields under the training-fitted preprocessing rules. The app validates the inputs and gives feedback on invalid files.

![Figure 21. Batch scoring and downloadable flags.](../figures_for_report/ui_batch.png)

## 17. RiskLens · Evaluation views

**Data & PCA.** Inspect the cohort, feature distributions, missingness, correlations, and PCA evidence. **Model Performance.** Compare all models on held-out metrics, ROC and precision–recall curves, calibration, and confusion counts. The published benchmark keeps the 0.50 cutoff.

![Figure 22. Data Insights and training feature evidence.](../figures_for_report/ui_data.png)

![Figure 23. Held-out metrics and discrimination curves.](../figures_for_report/ui_performance.png)

**Efficiency tab.** Compare size, fit time, and inference speed. **Error Analysis.** Compare error profiles and inspect selected-model segment results. Filters and operating points provide context for differences in error rates.

![Figure 24. Model efficiency comparisons.](../figures_for_report/ui_efficiency.png)

![Figure 25. Threshold-dependent error analysis.](../figures_for_report/ui_errors.png)

## 17A. RiskLens · Policy, explanations and methods

**Cost-Sensitive Policy.** Change the cost ratio to compare validation-derived policy choices. Held-out estimates use a validation-frozen threshold. The page also shows validation cost for the current user-selected cutoff.

![Figure 26. Cost-ratio control and validation-derived policy.](../figures_for_report/ui_policy.png)

**Explainability.** Inspect model-level feature evidence, including XGBoost’s published TreeSHAP summary. **About & methodology.** View training scope, methodology and evaluation limitations.

![Figure 27. Model explanation and feature evidence.](../figures_for_report/ui_explainability.png)

![Figure 28. About page with methodology and limitations.](../figures_for_report/ui_about.png)
## 18. Discussion and conclusion

The benchmark illustrates a distinction between discrimination and decisions. LightGBM produced the strongest held-out ranking in this suite. The validation-selected logistic reference gave the lowest held-out simulated 10:1 policy cost among the nine methods while using the smallest artifact. Different targets, review constraints and costs can favor a different operating point or model. PCA’s reduction was measurable. Its contribution to ranking was small and varied by split.

Two candidates per tree or booster provide a feasible CPU search with limited coverage. CV performance comes from a small training subsample and should not be treated as an uncertainty interval for the full training fit. The held-out split was also used in the prior course benchmark. It is an isolated split for this run rather than a newly acquired external cohort. No later cohort, absolute application timestamps or stable person ID were available. The single lender population, confidential outcome horizon and feature snapshot assumptions restrict causal, fairness and portability claims.

The project delivers nine reproducible pipelines, evaluation on aligned holdout rows, three systematic graded analyses and an interactive scoring interface. An external follow-up should compare with a lender export that meets the same scale and identifier constraints, verify availability for all input timestamps, and test performance on later cohorts. Additional work could evaluate protected attributes and proxies, calibration drift, review capacity and realistic costs before any operational use.

## 19. References

1. Home Credit Group. *Home Credit Default Risk*. Kaggle competition and data documentation, 2018. [Competition dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data)
2. Breiman, L. *Random Forests*. Machine Learning, 45, 5–32, 2001. [DOI](https://doi.org/10.1023/A:1010933404324)
3. Chen, T., and Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. KDD, 2016. [Author paper](https://arxiv.org/abs/1603.02754)
4. Ke, G., et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017. [Proceedings](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
5. Prokhorenkova, L., et al. *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS, 2018. [Proceedings paper](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf)
6. Lundberg, S. M., and Lee, S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS, 2017. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
7. Scikit-learn developers. *Probability Calibration*. [User guide](https://scikit-learn.org/stable/modules/calibration.html)
8. LightGBM developers. *LGBMClassifier*. [API documentation](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.LGBMClassifier.html)
9. CatBoost developers. *CatBoostClassifier*. [API documentation](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier)
10. Freund, Y., and Schapire, R. E. *A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*. Journal of Computer and System Sciences, 55(1), 119–139, 1997. [DOI](https://doi.org/10.1006/jcss.1997.1504)
11. Friedman, J. H. *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics, 29(5), 1189–1232, 2001. [DOI](https://doi.org/10.1214/aos/1013203451)
12. Scikit-learn developers. *Principal component analysis (PCA)*. [API documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)

## Appendix A · Hyperparameters and rules

**Table A1. Search candidates, selected settings in bold, and selected CV ROC AUC**

| Pipeline | Candidate 1 | Candidate 2 | Mean ± SD |
| --- | --- | --- | ---: |
| PCA + logistic | **Fixed 95% criterion** | — | 0.6119 ± 0.0193 |
| Decision tree | Depth 4, leaf 20 | **Depth 6, leaf 40** | 0.5786 ± 0.0177 |
| Random forest | 40 trees, depth 6 | **60 trees, depth 8** | 0.6084 ± 0.0133 |
| AdaBoost | 30 trees, rate 0.5 | **50 trees, rate 0.3** | 0.6183 ± 0.0219 |
| Gradient Boosting | 40 trees, depth 2 | **60 trees, depth 3** | 0.6291 ± 0.0117 |
| XGBoost | **40 trees, depth 3** | 70 trees, depth 4 | 0.6274 ± 0.0217 |
| Logistic reference | **Fixed, 3,000 max iterations** | — | 0.6173 ± 0.0122 |
| LightGBM | **40 trees, 15 leaves max** | 70 trees, 31 leaves max | 0.6265 ± 0.0135 |
| CatBoost | **40 iterations, depth 4, rate 0.1** | 70 iterations, depth 6, rate 0.1 | 0.6203 ± 0.0270 |

The fitted tree’s root partition uses `DAYS_EMPLOYED ≤ −1382.50` for the imputed employment value. The next split on that branch is `DAYS_BIRTH ≤ −12914.50`. Rules use imputed or encoded values. The thresholds describe associations learned from training data and should not be read as business policy. [Fitted tree’s top rules](../../results/audited/tables/decision_tree_rules.txt) · [All candidates and fold scores](../../results/audited/tables/cv_search.csv)

## Appendix B · Requirements coverage and reproduction

**Table B1. Course requirements and report evidence**

| Requirement | Evidence |
| --- | --- |
| Topic 5 scale, source and sampling | Section 2, Table 1, raw SHA-256 in run summary |
| Topic 5 leakage and meaningful missingness | Sections 3–4, Table 2, raw-column timing ledger |
| EDA and preprocessing (2) | Sections 2–4 and 7–8 |
| Benchmarking (5) | Sections 5–6, Tables 3–5, Appendix A |
| Three declared analyses (6) | Sections 7–10 (B), 11 (C), 12–13 (E) |
| Additional development and UI (2) | Sections 16–17A, Figures 19–28 |
| Topic 5 optional extension | Sections 14–15, Appendix C |

Use Python 3.12 and the pinned package versions. Place the Home Credit file in `data/raw/application_train.csv` and follow the repository README in order to install, test, train, evaluate and launch the UI. The training and evaluation scripts replace notebook execution. Reproduced aggregate evidence is written separately from the published tables. [Reproduction instructions](../../README.md#reproduce-the-final-run)

## Appendix C · Memo to the Head of Risk

**To** Head of Risk

**From** Team Larp, Credit Analytics

**Subject** Validation of an illustrative review threshold

A 0.50 cutoff produced no true-positive flags for any model on the 18,000 held-out applications. For a screening pilot with manual review, assess the validation-selected logistic model near its 0.0961 cutoff under the illustrative 10:1 cost assumptions. This was selected using validation data.

The cutoff flagged 5,337 applications (29.65%) and identified 779 of 1,453 adverse cases. It left 674 adverse cases unflagged, while flagging 4,558 non-adverse applications. Held-out cost was 627.67 units per thousand, down from 807.22 for approving all and 919.28 for approving none. This is a 22.24% simulated reduction against approving all. Higher assumed costs drive more flags. At 20:1, the validation-selected cutoff was 0.0520 and only 33.16% of applications fell below it on holdout.

Use these figures to size potential review capacity and prioritize further validation. Require actual loss given default, exposures, losses from unnecessary flags, and review costs before defining a policy. Verify the timestamp and permissible use of each feature, run an out-of-time review and investigate the income-band error differences. Evaluate customer impact with a governed, independently reviewed process. The current benchmark covers a single anonymized lender cohort.

## Appendix D · Additional benchmark figures

Figure D1 compares observed and mean predicted adverse rates in equal-width score bands. Figure D2 compares three resource measures from the efficiency study. Peak incremental memory varies with allocator reuse, as discussed in Section 11.

![Figure D1. Mean raw test score and observed adverse rate in occupied score bands.](../../results/audited/figures/score_bands.png)

![Figure D2. Warm latency, serialized size and observed incremental process RSS for all nine pipelines.](../../results/audited/figures/efficiency_resources.png)
