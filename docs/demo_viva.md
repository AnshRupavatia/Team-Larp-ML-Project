# Demo and viva rehearsal

## Before the TA arrives

1. Start the app from the project folder in PowerShell. Use the current 114-feature run.

   ```powershell
   $env:STREAMLIT_GLOBAL_DEVELOPMENT_MODE = "false"
   powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\run_demo.ps1 -RunDir "models/primary"
   ```

2. Open the local URL printed in the terminal, usually `http://localhost:8501`. Select **Gradient Boosting**, click **Score example**, and check that the app displays one scored row and a table with seven benchmarks. Keep the terminal running.
3. Click **Download example CSV**. In a text editor, save one copy as `demo_batch.csv` with its header and two identical data rows. Make another copy called `demo_invalid.csv` and change the `AMT_INCOME_TOTAL` header to `WRONG_COLUMN`. Close both files after saving.
4. Open these tabs in order: [data audit](../data/README_DATA.md), [results](../results/results.md), [ROC chart](../results/figures/evaluation/roc.png), [efficiency chart](../results/figures/evaluation/efficiency.png), [cost memo](../results/risk_memo.md), and the app. On a second machine, follow the [README](../README.md) to rebuild or copy only the listed demo artifacts.

## Live walkthrough, about 8 minutes

### 1. Utkarsh — Problem, data and leakage (1½ minutes)

1. Open the **data audit**. Say: “We used Home Credit to rank loan applications by risk of payment difficulty. The TA allowed one row per application for this topic. The ID cannot tell us whether someone applied more than once.”
2. Show **120,000 applications**, **114 retained predictors**, and about **8.1% adverse outcomes**. The seed-42 stratified sample kept the adverse rate close to the source.
3. Show the [training feature distributions](../results/figures/eda/feature_distributions.png) and [missingness plot](../results/figures/eda/missingness_by_class.png). Explain median imputation, missing indicators, and bounded one-hot encoding. These steps are fitted on training data.
4. Show the six exclusions in the audit: credit amount, annuity, goods price, and three external scores. Their availability before the lending decision was unverified. Removing them reduced XGBoost validation ROC AUC from **0.7475 to 0.6691**, so the 114-feature version is the primary benchmark.

### 2. Vraj — Training and benchmarking (1½ minutes)

1. Open the **benchmark results**. Point out the same **84,000 training / 18,000 validation / 18,000 test** split for every pipeline. Train on training rows, choose the model and thresholds on validation, and score the held-out test rows using saved models.
2. Name the prescribed methods: **PCA + Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, and XGBoost**. The seventh row is the plain Logistic Regression reference.
3. Explain that PCA compressed **260 encoded inputs to 69 components**, retaining **95.15%** of training variance. Compare its test ROC AUC of **0.6764** with **0.6761** for the reference. The reduction in dimensions had little effect on ranking in this run.
4. Point out that **Gradient Boosting** was selected on validation ROC AUC (**0.6701**) and scored **0.6803** on test. XGBoost had the highest test ROC AUC (**0.6808**) and AP (**0.1659**). Keep the validation choice fixed when explaining that comparison.

### 3. Ansh — Three analyses and cost trade-off (2 minutes)

1. **Visualization:** Show the ROC and [precision–recall charts](../results/figures/evaluation/precision_recall.png). Explain that ROC AUC measures ranking and that the adverse-class prevalence (**0.0807**) is the no-skill AP reference.
2. **Efficiency:** Show fit time versus test ROC AUC. Point out the Decision Tree's faster inference and the Random Forest's larger saved size. Explain that inference is measured on the same validation rows and normalized per 1,000 rows. The timing figures are approximate for the machine used.
3. **Errors:** Show that at **0.50**, Gradient Boosting caught **0 of 1,453** adverse test cases and produced **3 false flags**. Then point to the income and missingness comparisons in the report. The default threshold missed adverse cases throughout the groups.
4. **Optional cost extension:** Open the memo. The illustrative **10:1** policy chose **0.0777 on validation**. On test it caught **934 of 1,453** adverse cases, with **6,331 false flags**. Simulated cost fell from **807.4 to 640.1 per 1,000 applications**. Explain the missed-case versus false-flag trade-off and that these are illustrative costs.

### 4. Kabir — Show the app working (2 minutes)

1. Open the app tab and select **Gradient Boosting**. Click **Score example**. Explain that the saved pipeline handles preprocessing and predicts a score. Point to the threshold flag. The app displays the common **0.50** benchmark cutoff; the alternative policy is shown in the memo.
2. Click **Download example CSV** so the TA can see where to get the input format. Upload the prepared `demo_batch.csv`. Expect two rows with the same score because the inputs are identical.
3. Click **Download scores**. Open `scores.csv` and point out the two rows and the `row`, `score`, and `flag_at_threshold` columns.
4. Upload `demo_invalid.csv`. Expect a missing-column error naming `AMT_INCOME_TOTAL`. Upload the valid batch again to leave the app showing scores.
5. Scroll to the seven-model benchmark table. Close by pointing to the [README](../README.md) and [results report](../results/results.md) for reproduction details.

If the live app cannot start, show a rehearsal screenshot or your downloaded example and scored CSV, then use the saved figures and benchmark table. If time is short, show the dataset and leakage decision, model table, threshold trade-off, and valid upload/download flow first.

## Questions every member should be able to answer

- What does the adverse label measure? Why does a unique application ID leave repeat applicants unresolved?
- Which parts of preprocessing were fit on training only? What changes when the six timing-uncertain fields are removed?
- Why do ROC AUC and average precision help here? What happened to recall at the 0.50 threshold?
- How was the alternative cutoff chosen without using test results? What is the trade-off between missed adverse cases and false declines in the 10:1 scenario?
- What did each teammate implement, and how does an uploaded row reach a saved pipeline?

## Dataset approval

The team confirmed that the TA allowed application-level records for this project statement. The analysis uses unique applications and the file cannot identify repeat applicants. Predictor timing is addressed separately through the six exclusions.
