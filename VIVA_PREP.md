# Team Larp viva preparation

## One-page cheat sheet

| What to remember | Final benchmark |
| --- | --- |
| Data | Home Credit application table, 307,511 × 122 raw. 120,000 modeled applications, 114 retained predictors (98 numeric, 16 categorical), 8.07% adverse. |
| Splits | 84,000 / 18,000 / 18,000 stratified, seed 42. Holdout has 1,453 adverse and 16,547 non-adverse cases. |
| PCA | 69 of 265 encoded inputs, 95.10% explained variance. Test ROC AUC 0.6764 vs 0.6759 logistic reference. |
| Validation choice | Plain logistic, ROC AUC 0.6683. Fixed regularized classifier, max iterations 3,000. |
| Highest holdout ranking | LightGBM, ROC AUC **0.6807**, AP **0.1642**, Brier 0.07160, log loss 0.26521. 40 trees, 15 leaves max. |
| At 0.50 | Zero true positives for every model. Logistic confusion (TN, FP, FN, TP) = (16,547, 0, 1,453, 0). |
| 10:1 logistic policy | Frozen cutoff 0.0961. 779 adverse caught, 674 missed, 4,558 false flags, 70.35% below cutoff. Cost 627.67 per 1,000 vs 807.22 approve-all. |
| Best use of limited review | Under model-specific validation cutoffs targeting about 20% reviewed, PCA + logistic catches 600 and plain logistic catches 591 adverse cases. |
| Tuned models and settings | DT depth 6 / leaf 40, RF 60 trees / depth 8, Ada 50 / 0.3, GB 60 / depth 3, XGB 40 / depth 3, LightGBM 40 / 15 leaves, CatBoost 40 / depth 4 / 0.1. |
| CV | Three shuffled stratified folds on 6,000 training rows, two candidates per tuned estimator, maximize mean ROC AUC. Refit on 84,000. |
| Declared analyses | B visualization, C efficiency, E errors. All cover nine models. |
| Key limitations | Unique application key with no person linkage, anonymous target timing, one lender, reused course holdout, bounded CV, limited group screen. |

## Questions and model answers

1. **What problem did you solve?** Assign a payment-difficulty score to a completed application, compare ranking methods, and explore what flagging policies do to costs and error rates.
2. **Where are the data from?** Home Credit’s Default Risk competition. We use the labeled `application_train.csv` and retain the published binary target.
3. **What does the target mean?** Class 1 indicates a payment more than X days late on at least one of the first Y installments. Home Credit conceals X and Y. Class 0 is the source’s other class.
4. **What did you do with Lending Club’s late or current statuses?** Those categories are absent from the Home Credit file. We kept the source’s resolved binary labels, with zero unresolved outcomes.
5. **How did you satisfy one row per borrower?** The TA approved unique applications for Topic 5. There are zero duplicate `SK_ID_CURR` keys. The file cannot link the same person across applications.
6. **Why a sample?** It lowers compute for multiple fits while retaining 120,000 real applications and preserving the rare outcome’s proportion using stratified sampling.
7. **How did you split the data?** Label-stratified 70/15/15 with seed 42. Train holds 84,000, validation and test 18,000 each. The split manifest enforces disjoint unique keys and aligned labels.
8. **Why use a random split?** The input lacks absolute application dates. Application-relative day counts describe individual lookbacks. A future later cohort would allow an out-of-time split.
9. **What is leakage?** Using information unavailable at the planned prediction moment, or allowing evaluation data to influence fitted transformations or model selection.
10. **Which predictors were excluded?** The application key and outcome, plus current credit amount, annuity, goods price and three external risk scores with uncertain timing.
11. **How would you handle payment and recovery fields?** Drop own-loan performance fields for an application-time prediction. The single application table has none of those post-loan fields.
12. **Would you ever keep grade or interest rate?** That depends on when the intended model runs and when the fields are set. If the score precedes lender pricing or approval, final grade or interest may expose a later decision.
13. **What is the main preprocessing leakage check?** Split first, then fit each pipeline solely on its training subset or current CV training fold. Validation and test only use fitted transformations.
14. **What did you do with missing employment days?** Converted the anomalous 365243 placeholder to missing. Valid negative days are application-relative and retained.
15. **Why keep missingness indicators?** Missingness differed by observed class for some fields. A flag allows the classifier to distinguish a filled-in median from a genuinely observed value.
16. **How did you treat categorical values?** Impute a dedicated missing token, one-hot encode at most 25 categories per field and safely ignore previously unseen categories at scoring.
17. **Why keep very incomplete housing features?** Their missingness is measured and sometimes differs across outcomes. Retaining the value and missing flag tests their contribution without silently deleting the fields.
18. **What did you do with outliers?** Audited numerical summaries and avoided changing extreme values without source evidence. Used median imputation. The extreme income may still affect scaling and is a limitation.
19. **Why standardize for PCA?** Without scaling, large-unit numeric features could dominate the covariance decomposition simply by scale. We apply matching numeric scaling to the logistic pair.
20. **Why use a logistic baseline?** It is compact, interpretable at the coefficient level and gives a direct comparison for the PCA feature reduction.
21. **Why 69 PCA components?** That was the first retained count meeting the 95% training variance rule under the fitted preprocessing. Retained variance does not measure predictive value.
22. **Did PCA help?** Slightly on held-out ranking and AP. Validation AUC decreased from 0.6683 to 0.6622, fitting/inference cost increased and the artifact was larger.
23. **How do you tune a decision tree?** Final depth 6 and minimum leaf size 40 won from two joint candidates. Limiting depth and requiring a larger leaf restrain overfitting.
24. **What is the decision tree’s top split?** Imputed `DAYS_EMPLOYED` near −1382.50, with subsequent splits involving age and encoded attributes. The rules describe fitted decisions.
25. **How is random forest different from a single tree?** It averages trees trained on sampled rows and feature subsets, reducing variance at the expense of a larger artifact.
26. **How does AdaBoost work?** It sequentially reweights observations missed by weak learners. We used depth-two trees, selected 50 estimators and learning rate 0.3.
27. **What distinguishes Gradient Boosting from AdaBoost?** Gradient Boosting fits trees to improve a loss using gradients, while AdaBoost reweights examples according to earlier classification errors.
28. **What distinguishes XGBoost and LightGBM?** XGBoost builds regularized additive trees using gradients and second derivatives. LightGBM uses histogram-based leaf-wise growth. We used a deterministic CPU configuration for LightGBM.
29. **What is distinctive about CatBoost?** Its design includes ordered boosting and methods for categorical data. Our benchmark supplied common one-hot inputs, with standard symmetric trees and 40 iterations, to keep the representation comparable.
30. **What is your CV design?** Three stratified folds on 6,000 training rows, with each candidate refitting preprocessing inside each fold. Mean fold ROC AUC selects the candidate, then refit all training data.
31. **Why report mean and standard deviation?** The mean summarizes the measured fold result. The SD shows observed variability across three small folds, with no claim that it is a confidence interval.
32. **What does ROC AUC mean?** The probability a randomly chosen adverse case receives a higher score than a randomly chosen non-adverse one, with half credit for score ties.
33. **Why use AP?** It emphasizes precision and recall for the minority class. Random ranking is roughly prevalence, 0.0807 here.
34. **Why not rely on accuracy?** Predicting no adverse outcomes gives 91.93% accuracy and zero recall for adverse cases. Score ranking and error measures make this failure visible.
35. **Why keep a 0.50 benchmark when it gave zero true positives?** It makes the problem visible at a shared conventional cutoff. Separate validation-derived operating points demonstrate alternatives.
36. **Which model was best?** Logistic led validation AUC and was frozen as the primary model. LightGBM had the highest test AUC and AP. Logistic also had the lowest simulated test cost at 10:1 among the tested policies.
37. **What are balanced accuracy and MCC?** Balanced accuracy averages sensitivity and specificity. MCC summarizes association between labels and predictions using all four confusion entries.
38. **What did Analysis B cover?** Class counts, feature distributions, correlation, PCA projection, all-model ROC/PR, score histograms, reliability and confusion matrices.
39. **What did Analysis C show?** AUC versus fit cost and the measured trade-offs in warm inference, model size, complexity and RSS. Logistic was smallest, LightGBM trained fastest and AdaBoost took longest in this run.
40. **What did Analysis E show?** All models missed all positives at 0.50. Separate validation review-capacity cutoffs yielded useful differences. PCA + logistic caught 600 positives, DT caught 526 and made the most false flags.
41. **How did you compare model errors?** Used aligned holdout observations, compared FP/FN across segments and classified disagreement, and computed Jaccard overlap as shared errors divided by their union.
42. **What is a confidently wrong example?** A misclassification with a score far from its frozen cutoff. We aggregate the ten farthest errors in each direction per model to preserve applicant privacy.
43. **How does the cost objective work?** Multiply FN by the assumed miss penalty and FP by one, then normalize to 1,000 applications. Find the minimum on validation across every possible distinct score threshold and approve-all.
44. **What happens when the ratio rises?** It becomes more costly to miss an adverse case. The validation threshold generally falls, which sends more applications for review and increases false flags.
45. **What did calibration accomplish?** We fit sigmoid and isotonic on validation scores and tested reliability, Brier and log loss. AdaBoost improved substantially under calibration. Logistic’s raw scores performed slightly better than either calibration map.
46. **What is TreeSHAP?** An additive tree-model attribution that assigns a contribution to each encoded feature relative to a base margin. The contribution sum plus the base reconstructs the XGBoost raw margin.
47. **What did the fairness screen find?** Logistic’s 10:1 policy had higher false-positive rates in lower-income applications and higher false-negative rates in upper-income applications. This comparison is confined to income and this dataset.
48. **How does the app score an input?** It reads the saved schema, cleans fields, and calls the chosen serialized pipeline’s predicted probability. The class and risk label depend on the user’s selected cutoff.
49. **How did you validate the UI?** Launched actual Streamlit in a fresh Python environment, selected XGBoost, compared all models, scored a missing field, checked malformed upload and compared the CSV download with direct pipeline inference.
50. **What would you validate before deployment?** Feature timestamps, legal and operational feature approval, later cohorts, externally comparable outcomes, calibrated probability at deployment prevalence and realistic review/loss costs.
51. **What did you contribute personally?** Use your row below. Give the task, relevant commit or PR, how you verified it, and what you learned. Each member should also be able to explain the rest of the pipeline.

## Live demonstration

1. Open the report dataset section, the feature exclusion table and the two primary leaderboard numbers.
2. Launch the audited app using the README command. Select XGBoost, enable comparison and explanation, then score the example row.
3. Move the cutoff near the displayed raw probability and show how the risk flag and validation cost change. Explain that the slider is a 0.01 grid and the exact frozen logistic policy is 0.0961.
4. Clear the editable employment or income field and score the entered features. Download the example CSV, upload it and download the score results.
5. Open held-out metrics and the ROC/confusion panel. Explain zero recall at 0.50, then show the separately frozen review table and 10:1 memo.
6. Use one plot each from B, C and E. End with each member’s verified contribution and the limitations.

## Contribution table

| Member | Roll number | Completed tasks and verified outcome | Commit or PR evidence | Demo section rehearsed |
| --- | --- | --- | --- | --- |
| Utkarsh Rastogi | __________ | Cohort loader, preprocessing, source audit and EDA | `98bec74`, `54ffae4` | __________ |
| Vraj Vashi | __________ | Model training, frozen scoring and PCA variance evidence | `a276015`, `e2630a7` | __________ |
| Ansh Rupavatia | __________ | Evaluation, validation-frozen cost study and demo integration | `47b6473`, `1f2387b`, `6ef1660` | __________ |
| Kabir Ahuja | __________ | Demo launcher, feature-timing audit and rebuilt benchmark | `5535912`, `8653df0` | __________ |
