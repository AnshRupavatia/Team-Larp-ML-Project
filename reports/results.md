# Loan default benchmark results

The real run used 120,000 Home Credit loan applications and 120 source predictors. The seed-42 split contained 84,000 training, 18,000 validation and 18,000 test applications. The test split had 1,453 adverse outcomes (8.07%). The [data audit](data_audit.md) records provenance, exclusions and the unresolved approval for the application-level unit.

## Reproduce the evaluation

Install `requirements.txt` and follow the [run instructions](../README.md). With the team's validation predictions, run:

```powershell
python -m src.evaluate artifacts/run/predictions.csv --split validation --output artifacts/run/validation
```

The input contains `model_id,split,borrower_id,y_true,score,threshold,y_pred`. Use one row per model and borrower in the selected split and apply `score >= threshold` for the predicted label. All seven fitted benchmarks must score the same borrowers.

After freezing the choices on validation, use the separate test predictions and test output directory. The slice file uses `borrower_id,split,slice_name,slice_value`, one label per borrower for each preselected slice. The efficiency export uses `model_id,fit_seconds,inference_ms_per_1000,model_size_mib,machine,threads`. Record the same hardware and thread budget and time repeated warm predictions over identical rows.

## Freeze the error analysis groups

Use a borrower export with `borrower_id`, `split` and the approved model inputs after sentinel cleanup and before imputation. The column names below are examples. Pass the complete approved model input list to `--features`.

```powershell
python -m src.slices fit artifacts/splits/train_borrowers.csv --income income --features income loan_amount employment_type --output artifacts/run/slice_rules.json
python -m src.slices apply artifacts/splits/validation_borrowers.csv --rules artifacts/run/slice_rules.json --split validation --output artifacts/run/validation_slices.csv
```

The rules use the one-third and two-thirds quantiles of observed training income, with a separate group for missing income. Missingness groups count approved inputs with no value and use fixed thresholds of zero, up to 10%, and over 10%. Check group sizes on validation and record the frozen rules before opening test results. Use the same rules with `--split test` to generate test assignments. Check that all borrowers in the prediction export have group assignments. Report group counts and flag rates with small outcome denominators.

## Benchmark results

XGBoost was selected before opening test results. It had the highest validation ROC AUC. The table reports held-out results with the same 0.50 threshold for every model. Confusion counts are true negatives, false positives, false negatives and true positives. The Random Forest precision is undefined because it flagged zero applications.

| Model | Validation ROC AUC | Test ROC AUC | Test AP | Precision | Recall | F1 | TN / FP / FN / TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PCA + Logistic Regression | .7380 | .7461 | .2322 | .6190 | .0089 | .0176 | 16,539 / 8 / 1,440 / 13 |
| Decision Tree | .7066 | .7002 | .1890 | .6000 | .0083 | .0163 | 16,539 / 8 / 1,441 / 12 |
| Random Forest | .7259 | .7385 | .2286 | — | .0000 | .0000 | 16,547 / 0 / 1,453 / 0 |
| AdaBoost | .7405 | .7455 | .2258 | .7059 | .0083 | .0163 | 16,542 / 5 / 1,441 / 12 |
| Gradient Boosting | .7467 | .7537 | .2405 | .4722 | .0117 | .0228 | 16,528 / 19 / 1,436 / 17 |
| XGBoost | .7475 | .7576 | .2528 | .7500 | .0124 | .0244 | 16,541 / 6 / 1,435 / 18 |
| Logistic Regression reference | .7401 | .7503 | .2345 | .5161 | .0110 | .0216 | 16,532 / 15 / 1,437 / 16 |

The fitted PCA stage compressed 268 encoded inputs to 74 components and retained 95.04% of training variance. Relative to the paired Logistic Regression reference, PCA reduced dimensions but also reduced test ROC AUC by 0.0042 and AP by 0.0023. The fitted PCA preprocessing and projection increased serialized size for this implementation. The [component variance CSV](figures/evaluation/pca_variance.csv) contains the full curve.

The [validation timing sensitivity](figures/evaluation/timing_sensitivity.csv) tested a narrower input set by removing six loan and external-score fields with unverified timing. XGBoost's ROC AUC fell from 0.7475 to 0.6691. The primary benchmark describes the full application snapshot, and the sensitivity run shows why a claim about earlier scoring would need additional evidence.

## B. Data and prediction visualization

**Question:** How well do models rank adverse outcomes, and which training patterns help explain that separation?

The median observed `EXT_SOURCE_2` score was 0.443 among adverse training cases versus 0.574 among the other cases. For `EXT_SOURCE_3`, the medians were 0.386 and 0.546. The distributions overlap. `COMMONAREA_AVG` was missing more often among adverse cases (73.90% versus 69.43%), so the absence of a value can carry information. These are associations in the training cohort.

[Training class balance](figures/eda/class_balance.png) · [Feature distributions](figures/eda/feature_distributions.png) · [Missingness by class](figures/eda/missingness_by_class.png) · [Categorical outcome rates](figures/eda/categorical_default_rates.png)

All models exceeded the prevalence reference of 0.0807 in average precision. XGBoost and Gradient Boosting led the held-out ranking metrics. The score band chart compares mean score with the observed outcome rate. At extreme scores there are fewer observations, and the model scores should not be treated as calibrated lending probabilities.

[Held-out ROC curves](figures/evaluation/roc.png) · [Precision–recall curves](figures/evaluation/precision_recall.png) · [Score bands](figures/evaluation/score_bands.png)

## C. Model efficiency

**Question:** Which model offers the best trade-off between ranking and computing cost?

Each pipeline fit once on the same 84,000 rows, using a two-thread budget on the same Windows machine. Inference is the median of five warmed predictions on the same 18,000 validation rows, normalized to 1,000 rows. File size is the full saved pipeline. Timing varies by hardware.

| Model | Fit seconds | Inference ms / 1,000 | Size MiB |
| --- | ---: | ---: | ---: |
| PCA + Logistic Regression | 4.04 | 7.70 | 0.180 |
| Decision Tree | 3.77 | 6.53 | 0.028 |
| Random Forest | 7.17 | 11.88 | 2.509 |
| AdaBoost | 78.30 | 53.81 | 0.121 |
| Gradient Boosting | 83.05 | 8.12 | 0.154 |
| XGBoost | 3.79 | 7.45 | 0.187 |
| Logistic Regression reference | 3.88 | 7.45 | 0.024 |

The depth-six Decision Tree was the quickest at inference and had the lowest ROC AUC. The 100-tree Random Forest was the largest. Of the three boosting methods, the 100-estimator XGBoost configuration had the shortest fit and the best test ROC AUC on this run. [Fit time versus ROC AUC](figures/evaluation/efficiency.png)

## E. Error analysis

**Question:** Which errors dominate at 0.50, and do they cluster in particular groups?

At the shared cutoff, XGBoost caught 18 of 1,453 adverse cases and falsely flagged 6 of 16,547 other cases. Every model missed at least 98.7% of adverse cases. Class imbalance and the score distributions help explain why a ranking advantage does not translate into high recall at this cutoff. The [cost memo](risk_memo.md) tests lower thresholds chosen on validation.

Training income cutoffs were 117,000 and 180,000. For XGBoost, misses were 509/519 in the low group, 552/559 in the middle group and 374/375 in the high group. Gradient Boosting missed 509/519, 553/559 and 374/375 respectively. These counts indicate that the cutoff is severe across all income groups. The high-income group had only one true positive for each of these two models, so small differences should be interpreted cautiously.

In the group with more than 10% missing inputs, XGBoost missed 1,069/1,083 adverse cases and falsely flagged 5/11,253 non-adverse cases. In the group with no missing inputs, it missed all 35 adverse cases out of 522 applications. Missingness groups differ in size and prevalence, so counts alone cannot establish why models make mistakes or demonstrate fairness. The [all-model slice table](figures/evaluation/slice_errors.csv) gives both denominators for every group. Small outcome groups are flagged in the export.

At the **0.1105 cutoff chosen on validation for the illustrative 10:1 cost ratio**, XGBoost caught 809 of 1,453 adverse cases (55.7% recall), and 809 of 4,015 flagged cases were adverse (20.1% precision). The median observed `EXT_SOURCE_2` was **0.314 in caught cases** and **0.576 in missed cases**. For `EXT_SOURCE_3`, the corresponding medians were **0.252** and **0.528**. Missed adverse cases looked less risky on these inputs, which is one plausible explanation for their lower scores. These are descriptive comparisons and cannot assign causes. At 0.50 only 18 adverse cases were caught, so that cutoff's feature summaries are much less stable. [Missed versus caught comparison with nonmissing denominators](figures/evaluation/adverse_case_comparison.csv)

The [validation metrics](figures/evaluation/validation_metrics.csv) and [held-out metrics](figures/evaluation/test_metrics.csv) are aggregate exports from this run. The split tests this sample only. Generalization to a later period, other lenders, or repeat borrowers remains unverified.
