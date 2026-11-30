# Loan default benchmark results

The primary run used 120,000 Home Credit loan applications and 114 source predictors. The seed-42 split contained 84,000 training, 18,000 validation and 18,000 test applications. The test split had 1,453 adverse outcomes (8.07%). The [data audit](../data/README_DATA.md) records provenance, exclusions and professor approval of the dataset as reported by Kabir on 28 November 2026.

## Reproduce the evaluation

Install `requirements.txt` and follow the [run instructions](../README.md). With the team's validation predictions, run:

```powershell
python -m loan_default.evaluate models/reproduced/predictions.csv --split validation --output models/reproduced/validation
```

The input contains `model_id,split,borrower_id,y_true,score,threshold,y_pred`. Use one row per model and borrower in the selected split and apply `score >= threshold` for the predicted label. All seven fitted benchmarks must score the same borrowers.

After freezing the choices on validation, use the separate test predictions and test output directory. The slice file uses `borrower_id,split,slice_name,slice_value`, one label per borrower for each preselected slice. The efficiency export uses `model_id,fit_seconds,inference_ms_per_1000,model_size_mib,machine,threads`. Record the same hardware and thread budget and time repeated warm predictions over identical rows.

## Freeze the error analysis groups

Use a borrower export with `borrower_id`, `split` and the approved model inputs after sentinel cleanup and before imputation. The column names below are examples. Pass the complete approved model input list to `--features`.

```powershell
python -m loan_default.analysis.slices fit data/processed/primary/train_borrowers.csv --income income --features income loan_amount employment_type --output models/reproduced/slice_rules.json
python -m loan_default.analysis.slices apply data/processed/primary/validation_borrowers.csv --rules models/reproduced/slice_rules.json --split validation --output models/reproduced/validation_slices.csv
```

The rules use the one-third and two-thirds quantiles of observed training income, with a separate group for missing income. Missingness groups count approved inputs with no value and use fixed thresholds of zero, up to 10%, and over 10%. Check group sizes on validation and record the frozen rules before opening test results. Use the same rules with `--split test` to generate test assignments. Check that all borrowers in the prediction export have group assignments. Report group counts and flag rates with small outcome denominators.

## Benchmark results

Gradient Boosting had the highest validation ROC AUC and was selected before scoring the primary run on test. The table uses the same 0.50 threshold for every model. Confusion counts are true negatives, false positives, false negatives and true positives. A dash indicates undefined precision when a model flagged zero applications.

| Model | Validation ROC AUC | Test ROC AUC | Test AP | Precision | Recall | F1 | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PCA + Logistic Regression | .6620 | .6764 | .1614 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |
| Decision Tree | .6298 | .6381 | .1295 | .2667 | .0028 | .0054 | 16,536 / 11 / 1,449 / 4 |
| Random Forest | .6623 | .6709 | .1611 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |
| AdaBoost | .6635 | .6727 | .1566 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |
| Gradient Boosting | .6701 | .6803 | .1596 | .0000 | .0000 | .0000 | 16,544 / 3 / 1,453 / 0 |
| XGBoost | .6691 | .6808 | .1659 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |
| Logistic Regression reference | .6685 | .6761 | .1588 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |

PCA compressed 260 encoded inputs to 69 components and retained 95.15% of training variance. Relative to the Logistic Regression reference, the PCA pipeline had nearly identical test ROC AUC (0.6764 versus 0.6761) and slightly higher AP (0.1614 versus 0.1588). Its saved projection increased the pipeline size. The [component variance CSV](tables/pca_variance.csv) contains the full curve.

The primary run excludes six loan and external-score fields whose availability before the decision could not be established. The original 120-feature retrospective benchmark used the same applications in each split. XGBoost validation ROC AUC moved from 0.7475 in the retrospective run to 0.6691 in the primary run. The [timing comparison](tables/timing_sensitivity.csv) preserves both sets of metrics for all seven models.

## B. Data and prediction visualization

**Question:** How well do models rank adverse outcomes, and which training patterns help explain that separation?

Median income was 135,000 among adverse training cases and 148,500 among the other cases. Median age was 39.1 and 43.4 years respectively. The distributions overlap. `COMMONAREA_AVG` was missing more often among adverse cases (73.90% versus 69.43%), so the absence of a value can carry information. These are associations in the training cohort.

[Training class balance](figures/eda/class_balance.png) · [Feature distributions](figures/eda/feature_distributions.png) · [Missingness by class](figures/eda/missingness_by_class.png) · [Categorical outcome rates](figures/eda/categorical_default_rates.png)

All models exceeded the prevalence reference of 0.0807 in average precision. XGBoost had the highest test ROC AUC and average precision, and Gradient Boosting was close on ROC AUC. The score band chart compares mean score with observed outcome rates. Few observations fall in the extreme bands, and the scores are uncalibrated.

[Held-out ROC curves](figures/evaluation/roc.png) · [Precision–recall curves](figures/evaluation/precision_recall.png) · [Score bands](figures/evaluation/score_bands.png)

## C. Model efficiency

**Question:** Which model offers the best trade-off between ranking and computing cost?

Each pipeline fit once on the same 84,000 rows with a two-thread budget on one Windows machine. Inference is the median of five warmed predictions on the same 18,000 validation rows, normalized to 1,000 rows. File size is the full saved pipeline. Automated tests ran alongside part of the benchmark, so treat these times as approximate measurements under local load.

| Model | Fit seconds | Inference ms / 1,000 | Size MiB |
| --- | ---: | ---: | ---: |
| PCA + Logistic Regression | 10.48 | 21.99 | 0.164 |
| Decision Tree | 10.10 | 19.46 | 0.027 |
| Random Forest | 21.68 | 35.84 | 2.453 |
| AdaBoost | 211.00 | 128.59 | 0.121 |
| Gradient Boosting | 259.95 | 33.15 | 0.154 |
| XGBoost | 14.19 | 24.76 | 0.184 |
| Logistic Regression reference | 9.88 | 20.31 | 0.024 |

The depth-six Decision Tree was the quickest at inference and had the lowest ROC AUC. The 100-tree Random Forest was the largest. Of the three boosting methods, the 100-estimator XGBoost configuration had the shortest fit and the best test ROC AUC on this run. [Fit time versus ROC AUC](figures/evaluation/efficiency.png)

## E. Error analysis

**Question:** Which errors dominate at 0.50, and do they cluster in particular groups?

At 0.50, Gradient Boosting missed all 1,453 adverse cases and falsely flagged 3 of 16,547 other cases. Decision Tree was the only model that caught any adverse cases (4 of 1,453), with 11 false flags. Most scores were below 0.50. The [cost memo](risk_memo.md) tests lower thresholds chosen on validation.

Training income cutoffs were 117,000 and 180,000. Gradient Boosting and XGBoost missed all observed adverse cases in the low (519), middle (559), and high (375) income groups. Gradient Boosting's three false flags fell in the middle and high income groups, one among 6,017 non-adverse cases and two among 5,012, respectively.

Gradient Boosting missed all 1,082 adverse cases in the group with more than 10% missing inputs, with 2 false flags among 11,256 non-adverse cases. It missed all 74 adverse cases in the no-missing-input group, with no false flags among 998 non-adverse cases. At this cutoff, the selected model's zero recall across groups limits what these differences tell us. The [all-model slice table](tables/slice_errors.csv) gives both denominators for every group.

At the **0.0777 validation cutoff for the illustrative 10:1 cost ratio**, Gradient Boosting caught 934 of 1,453 adverse cases (64.3% recall), and 934 of 7,265 flagged cases were adverse (12.9% precision). Caught cases had a median age of about 35.7 years and median income of 135,000. Missed cases had a median age of about 48.5 years and median income of 157,500. These descriptive differences suggest why some adverse cases may score lower, but cannot establish causes. [Missed versus caught comparison with nonmissing denominators](tables/adverse_case_comparison.csv)

The [validation metrics](metrics/validation_metrics.csv) and [held-out metrics](metrics/test_metrics.csv) are aggregate exports from this run. The split tests this sample only. Generalization to a later period, other lenders, or repeat borrowers remains unverified.
