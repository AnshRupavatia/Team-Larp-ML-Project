# Loan default prediction implementation plan

> Historical document. Use the [current runbook](../docs/REPRODUCTION.md) for executable paths.

**Team** — Utkarsh Rastogi, Vraj Vashi, Ansh Rupavatia, and Kabir Ahuja. Add GitHub handles at kickoff.  
**Project window** — Wednesday 25 to Saturday 28 November 2026, IST.  
**Deadline** — Saturday evening. Aim to finish the required work by Friday 20:00, freeze the release Saturday at 14:00, and submit by 17:00 or earlier if the course cutoff requires it.

## 1. Course requirements and evidence

| Course source | Marks | Evidence to submit | Owner |
| --- | ---: | --- | --- |
| Marking scheme §1, p. 1. EDA and preprocessing | 2 | Dataset and target profile, plots, cleaning decisions, missingness analysis, decision-time feature audit, and a reproducible borrower split. | Utkarsh Rastogi |
| Marking scheme §2, p. 1. Benchmarking | 5 | PCA (1), Random Forest (1), all prescribed boosting methods (2), Decision Tree (1). The team confirmed **AdaBoost, Gradient Boosting, and XGBoost**. Compare all required runs on the same split and explain results. | Vraj Vashi runs models, Ansh Rupavatia reports |
| Marking scheme §3, pp. 1–3. Three selected analyses | 6 | **B. Data & Prediction Visualization**, **C. Model Efficiency Analysis**, **E. Error Analysis**. Each needs a consistent experiment across models, suitable metrics and visuals, and an interpretation. Two marks each. | Ansh Rupavatia, with Utkarsh Rastogi EDA and Vraj Vashi timing |
| Marking scheme §4, p. 3. Additional development and UI | 2 | Live Streamlit demo with a fitted pipeline. Include batch upload, input validation, downloadable scores, and the benchmark table as meaningful enhancements. | Kabir Ahuja |
| Marking scheme §5, pp. 3–4. Presentation and individual viva | 5 | Four speakers, shared rehearsal and individual questions on the full implementation, methods, metrics, findings, and limitations. | All four |
| Topic 5, p. 1. Data and methodology | Required | Real lender or regulator dataset, ≥100,000 distinct borrowers, ≥50 source features, one row per borrower, justified sampling, missingness and leakage audit. | Utkarsh Rastogi, independently checked by Ansh Rupavatia |
| Topic 5, p. 1. Cost-sensitive lending | Optional | Compare approval policies across cost assumptions and write a short memo to the Head of Risk. Section 5 defines the scope and timing. | Ansh Rupavatia and Kabir Ahuja |

The five graded rows sum to **20 marks**. The PDFs welcome meaningful extensions without specifying bonus marks beyond 20. Reserve time for the cost exercise while protecting the core submission. [Marking scheme](../docs/rubric/ML_project.pdf) · [Topic 5 brief](../docs/rubric/Topic5_Loan_Default_Prediction.pdf)

## 2. Dataset acceptance and leakage checks

**Wednesday 13:00 decision.** Utkarsh Rastogi checks the exact file and the data dictionary, and Ansh Rupavatia reviews the evidence. Use the first source that passes. Kabir Ahuja checks the course submission instructions and helps establish a course-approved alternative if the first candidates are inconclusive.

| Candidate | What to check immediately |
| --- | --- |
| **LendingClub**, suggested in the topic PDF | Check the exact accepted-loan export for a populated, documented borrower-level member key. Count eligible distinct keys after excluding unresolved outcomes. Keep settled cases with an explicit label mapping, such as fully paid versus charged off or documented default. Confirm data access and allowed use. [LendingClub dataset listing](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **Bondora loan data**, a second lead | Locate a permitted export and check that it exposes a stable borrower-level key, such as a verified `PartyId`. Check the distinct count after outcome and follow-up filters. Define a common outcome horizon if using a default date and censor loans with insufficient follow-up. Access and the eligible count still need verification. [Lender description](https://goandgrow.eu/en/blog/understanding-detailed-borrower-loan-data-bondora/) · [Study describing the borrower identifier](https://thesai.org/Downloads/Volume14No7/Paper_53-DefBDet_An_Intelligent_Default_Borrowers_Detection_Model.pdf) |
| **Home Credit Default Risk**, conditional alternative | The source describes its table as one row per loan application. Uniqueness of `SK_ID_CURR` establishes application uniqueness. Use this source only with independent evidence that each retained record represents a distinct borrower, or explicit course approval of the application-level unit. Describe its payment-difficulty label accurately if approved. [Home Credit data description](https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv) |

**Acceptance evidence in `reports/data_audit.md`:**

- Record the exact version, provider, file, source URL, access terms, original shape and target definition. Count original source features excluding identifiers, outcome fields, and metadata. Also report the number of model inputs retained after the leakage audit, before encoding. Aim to retain 50 or more usable source predictors where supported. Keep all unavailable or leaking fields excluded.
- Verify borrower-key semantics in source documentation. Count missing IDs and repeated borrowers. Exclude records without a verified key. For repeated borrowers, pick one index application by a documented rule based on information such as origination date, independent of the eventual label. Apply outcome eligibility to that index record. Report the row counts after each step and prove the final borrower ID is unique and nonmissing.
- Confirm at least **100,000 distinct eligible borrowers** and **50 genuine source features**. Use the full eligible cohort if practical. Otherwise use a fixed-seed (`42`) sample of **120,000**, or all eligible borrowers if the count is between 100,000 and 120,000. For a stratified sample, compare the original and sampled target prevalence and one or two relevant distributions, such as origination cohort and product or income band. Record the memory and runtime reason for sampling.
- If no candidate passes by 13:00, Kabir Ahuja asks the instructor that day for a qualifying export or a documented ruling on the proposed alternative. Record the unresolved criterion and keep the four coding streams moving with shared synthetic fixtures. Course compliance remains pending until there is qualifying evidence or a documented ruling. Fixtures provide integration checks.
- In `reports/feature_decisions.csv`, record each input's meaning, earliest availability, and keep/drop reason. Exclude outcome fields and their derivatives, current-loan payments, balances updated after approval, recoveries, collections, IDs, and fields whose decision-time availability cannot be established. Derive the label in the data loader, then keep all label source fields outside the model inputs. Use only prior history that was available at the agreed scoring time.
- Use training rows for model-guiding EDA such as relationships, missingness by class, and feature/target plots. Record missingness overall and by class on training rows, inspect documented sentinel values, and explain imputation and any missing indicators. Use fixed published rules for the initial cohort and sampling audit.

## 3. Shared implementation contract

Agree on this contract by **Wednesday 10:30**. Utkarsh Rastogi publishes a small fixture under `tests/fixtures/` at kickoff with numeric and categorical columns, missing values, repeated and missing borrower keys, and both classes. Utkarsh Rastogi translates source names to internal `borrower_id` and `target` and publishes the real feature schema by 18:00. Vraj Vashi exports fixture predictions and a fitted demo pipeline Wednesday afternoon so Ansh Rupavatia and Kabir Ahuja can verify the real interfaces before the evening integration.

| Handoff | Contract | Owner to consumer |
| --- | --- | --- |
| Data and split | `src/data.py` returns features, binary target (`1` means the documented adverse outcome), borrower key, and split labels. Save a split manifest locally. Use a single stratified 70/15/15 split with seed 42. If reliable origination dates allow a temporal evaluation, agree and document time cutoffs before experiments. Verify disjoint borrower IDs and both classes in every partition. | Utkarsh Rastogi → Vraj Vashi and Ansh Rupavatia |
| Input and preprocessing | `src/preprocess.py` builds an unfitted transformer. Fit numerical median imputation, selected missing indicators, categorical imputation and bounded one-hot encoding on training rows. Handle unseen categories and record schema names, types and allowed missing values in `artifacts/input_schema.json`. | Utkarsh Rastogi → Vraj Vashi and Kabir Ahuja |
| Trained models and validation | `src/models.py` defines the pipelines. `src/train.py` writes `artifacts/models/<model_id>.joblib`, `run_metadata.json` with model settings, seeds and split identity, and validation predictions in `artifacts/predictions.csv`. Use stable IDs `pca_logistic`, `decision_tree`, `random_forest`, `adaboost`, `gradient_boosting`, `xgboost`, and `logistic_reference`. | Vraj Vashi → Ansh Rupavatia and Kabir Ahuja |
| Prediction and metrics | One prediction row per `model_id, split, borrower_id`, with `y_true, score, threshold, y_pred`. Ansh Rupavatia checks every model has the same IDs and labels. Use `metrics.csv` with one row per model and split, including the threshold. `efficiency.csv` records fit time, inference time per 1,000 rows, serialized size, and machine/thread settings. | Vraj Vashi times fit → Ansh Rupavatia measures inference and reports → Kabir Ahuja displays aggregate metrics |
| Final test and report | After model, threshold and analysis settings are recorded, Ansh Rupavatia runs the final test scoring against the frozen artifacts. Save and reuse the resulting predictions to make figures and debug report formatting. | Ansh Rupavatia → entire team |

**Required benchmarks.** Fit PCA + Logistic Regression, Decision Tree, Random Forest, AdaBoost, Gradient Boosting and XGBoost. For PCA, compare against Logistic Regression on the same scaled inputs without PCA. Report components, retained variance, and the change in accuracy metrics and efficiency. Include this reference in B, C and E so all fitted benchmark pipelines receive the same analysis. Keep a simple no-skill prevalence reference in the metrics and PR plot.

**Comparable experiments.** Use the same eligible features, training rows and validation/test partitions for every pipeline. Scale as needed for the paired PCA comparison. Use fixed modest tree depths and estimator counts, a predictable CPU thread budget, and a capped encoded feature width. Run a small Thursday pilot to check PCA memory and boosting runtime. If full-data training is too slow, use the documented common sample and lower estimator counts. If dense PCA still exceeds memory, use IncrementalPCA on batches of the same training rows and report retained variance. Record settings and the threshold policy before opening the test results.

**Evaluation.** Select the main model using validation ROC-AUC. Report ROC-AUC, average precision (AP, with the PR curve shown), default-class precision, recall and F1, and confusion counts at a shared **0.50** threshold, plus prevalence for context. A score can rank risk well and still be poorly calibrated. Label it as a model score in the UI unless calibration is assessed. Log any optional cost thresholds chosen on validation and evaluate the fixed choices on test. Report test metrics for all pipelines, including the PCA reference.

## 4. Three selected analyses

Ansh Rupavatia uses the frozen test predictions and a common layout. Each analysis in `reports/results.md` includes a question, method, result and interpretation supported by actual figures or tables.

| Selected activity | Deliverable for all fitted benchmarks |
| --- | --- |
| **B. Data & Prediction Visualization (2 marks)** | Utkarsh Rastogi plots class balance, missingness, and at least two class-conditional feature distributions or relationships. Ansh Rupavatia overlays ROC and PR curves and plots observed adverse-outcome rate by predicted-score band for every pipeline. Discuss overlap between classes, differences between scores and actual outcomes, and the effect of class imbalance. |
| **C. Model Efficiency Analysis (2 marks)** | Compare end-to-end training time, warm inference time per 1,000 identical rows over repeated runs, serialized pipeline size in MiB, and ROC-AUC. Use the same machine and thread budget. Include a performance-versus-time figure and describe complexity settings such as tree counts/depth or PCA components. Explain the speed, size and predictive-performance trade-offs. |
| **E. Error Analysis (2 marks)** | Report all confusion counts, false negative rates among actual adverse outcomes, and false positive rates among actual non-adverse outcomes. Compare models in two or three borrower slices chosen on training/validation, such as income bands and missingness bands. Show each denominator, flag small groups, and inspect a few anonymized error patterns for plausible explanations. |

## 5. UI, optional extension and presentation

**UI for the development marks.** Kabir Ahuja builds a single Streamlit application with a model selector, synthetic sample or CSV upload, input checks, displayed model scores and risk flags at the stated threshold, a downloadable batch output, and an aggregate benchmark table. Use the fitted preprocessing-plus-model pipeline and the published input schema. Test a valid sample, a valid batch, missing or malformed columns, an unseen category, and a missing model artifact. Keep the app runnable locally for the presentation.

**Cost-sensitive lending extension.** Ansh Rupavatia adds a small evaluation routine and drafts `reports/risk_memo.md`, addressed to **Head of Risk**. Kabir Ahuja can show the resulting table or plot in the UI. Use the validation-selected model. Interpret a positive flag as a hypothetical decline/review in the policy simulation, so approving an adverse case is a false negative and declining a non-adverse case is a false positive. Minimize validation cost per applicant, `(cost_FN × FN + cost_FP × FP) / N`, at plausible illustrative ratios of **5:1, 10:1 and 20:1**. Justify the assumptions in terms of lending loss versus foregone return. If the team has capacity, prepare and record the ratios and validation thresholds before Friday's test run. After the core gate passes, spend up to two hours comparing those frozen policies on the saved test scores with the 0.50 policy and approve-all. Show approval rate, missed adverse outcomes, false declines and cost per 1,000 applicants in normalized units. Explain how the chosen threshold changes and recommend one policy under the stated assumptions.

**Presentation and viva.** Kabir Ahuja assembles a short deck from each member's section. Utkarsh Rastogi covers problem, data and leakage. Vraj Vashi covers the benchmark and PCA comparison. Ansh Rupavatia covers metrics, findings and limits. Kabir Ahuja demos the UI and reproducibility. Each member answers questions on the entire system, including how a raw row becomes a score, why test is held out, how the three boosting models differ, how error rates are calculated, and what each member contributed.

## 6. Parallel work and GitHub ownership

Each member uses their own GitHub account and branch. Open a draft PR Wednesday, request a review from the assigned teammate, and merge substantive code and documentation under the actual authors' accounts. Kabir Ahuja coordinates integration. Ansh Rupavatia edits the final results report. Utkarsh Rastogi keeps source and EDA notes in the data report, which the final report links.

| Member and branch | Independent Wednesday work | Integration and final output | Reviewer |
| --- | --- | --- | --- |
| **Utkarsh Rastogi — Data and EDA** · `feat/data-eda` | Get and audit source; create `src/data.py`, `src/preprocess.py`, `reports/data_audit.md`, `reports/feature_decisions.csv` and `reports/figures/eda/`. | Deliver schema and split; make the EDA reproducible and support cohort/leakage checks. Own the data portion of the presentation. | Ansh Rupavatia |
| **Vraj Vashi — Pipeline and models** · `feat/models-training` | Implement `src/models.py`, `src/train.py` and fixture training, including PCA and its reference. Build timing and export hooks. | Run all pipelines, produce validation artifacts, freeze settings and give Ansh Rupavatia artifacts for test. Own benchmark methodology and model explanations. | Utkarsh Rastogi |
| **Ansh Rupavatia — Evaluation and research report** · `feat/evaluation-analysis` | Build `src/evaluate.py` and the B/C/E analyses against fixture predictions, and prepare a pipeline smoke check. | Verify split and artifact alignment, run final test, publish `reports/results.md` and `reports/figures/evaluation/`. Own optional memo once core work passes. | Kabir Ahuja |
| **Kabir Ahuja — UI and reproducibility** · `feat/ui-docs` | Build `app.py` against the shared schema and a fixture pipeline; own `README.md`, `requirements.txt` and `.gitignore`. Confirm submission requirements. | Connect real artifacts, test clean setup and UI, assemble slides and demo, and submit. Add optional policy visualization if the cost analysis is ready. | Vraj Vashi |

Keep the raw borrower CSVs, row-level predictions and split manifests, model binaries, and credentials local. Commit code, the synthetic fixture, aggregate plots and metrics permitted by the source terms, and the report. The README provides exact environment setup, data acquisition, fixture smoke, training, evaluation and app commands, and points to the report and figures.

## 7. Timeline and acceptance checks

| When (IST) | Work and acceptance gate |
| --- | --- |
| **Wed 25 Nov, 09:00–10:30** | Create the shared repository, assign names and branches, confirm submission instructions, and agree on the fixture and artifact formats. |
| **Wed 10:30–18:00** | Four streams work on their owned files in parallel. Utkarsh Rastogi and Ansh Rupavatia record the dataset decision by **13:00**. Kabir Ahuja checks alternatives if needed. Utkarsh Rastogi publishes the real feature schema and split manifest by **18:00** if the source passes. All four open meaningful draft PRs. |
| **Wed 18:00–21:00** | Kabir Ahuja integrates the shared contract and the four modules. Run fixture training → save → load → score → show in app. Verify the evaluation script can read the prediction format. |
| **Thu 26 Nov, 09:00–20:00** | Vraj Vashi starts a runtime pilot on real training rows, then fits all benchmarks. Ansh Rupavatia reviews validation exports and drafts analysis figures. Utkarsh Rastogi checks cohort, features and leakage. Kabir Ahuja integrates one real model as soon as it arrives. By 20:00, aim for all trained pipelines, common validation metrics and a working UI. |
| **Fri 27 Nov, 09:00–15:00** | Freeze inputs, models, threshold rules, selected model and error slices by **12:00**. Include optional cost thresholds in this freeze if ready. Ansh Rupavatia evaluates the held-out test partition while Utkarsh Rastogi checks counts and leakage, Kabir Ahuja checks reproducibility and the app, and Vraj Vashi resolves artifact mismatches. By 15:00, check every required rubric row against actual outputs. |
| **Fri 15:00–20:00** | Finish report and slides. If the core gate passes, Ansh Rupavatia and Kabir Ahuja timebox the optional cost comparison and memo. Rehearse presentation and individual viva at **18:00**. End at **20:00** with a complete submission candidate. |
| **Sat 28 Nov, 09:00–14:00** | Perform a fresh-clone setup and fixture smoke on a second team machine. Run the demo with frozen real artifacts, verify figures and metrics against the run, and check access to the submission link and four contributors' PRs. Fix blocking defects and freeze at **14:00**. |
| **Sat 14:00–17:00** | Kabir Ahuja submits the repository link and course-required files by **17:00** or earlier if the announced cutoff requires it. Keep the receipt and leave the evening as buffer. |

### Implementation acceptance tests

| Check | Pass condition |
| --- | --- |
| Cohort boundaries, Utkarsh Rastogi and Ansh Rupavatia | A fixture with repeated borrowers and a missing key is handled according to the documented rules. The real audit shows sample rows = distinct nonmissing borrower keys ≥100,000, and at least 50 genuine source features. |
| Split and leakage, Utkarsh Rastogi and Ansh Rupavatia | The same data version and seed produce the same partitions. The split intersections are empty. Label fields, IDs and post-decision columns are absent from model inputs. Training can finish with test rows unread by the model code. |
| Pipeline and exports, Vraj Vashi and Ansh Rupavatia | All seven fitted pipelines score the same validation and test IDs. Scores are finite and within [0, 1]. For the saved demo model, scores before and after loading agree. The saved PCA variance report and confusion totals agree with the run artifacts. |
| Analyses, Ansh Rupavatia | B, C and E each include seven model entries, whether shown as plots or table rows. Hand-check one confusion matrix and one slice from exported predictions. Display the recorded timing protocol and model sizes. |
| UI and reproduction, Kabir Ahuja and Vraj Vashi | Follow the README on a second machine. One synthetic input and a valid batch score through a real saved pipeline. A malformed upload gives an actionable message, and the CSV download matches the UI rows and scores. |

### Final release checklist

- [ ] **Utkarsh Rastogi / Ansh Rupavatia** sign off on provider, eligible borrower count and key, source and retained feature counts, label, sampling rationale, leakage audit, missingness, and independent split checks.
- [ ] **Vraj Vashi / Ansh Rupavatia** verify all six required benchmarks and the paired PCA reference. Check ROC-AUC/AP, threshold metrics, distinct validation and test outputs, and the PCA variance report.
- [ ] **Ansh Rupavatia** verifies B, C and E each contain evidence for every fitted benchmark, a figure or table, and written interpretation. Check confusion denominators and timing conditions.
- [ ] **Kabir Ahuja / Vraj Vashi** run the app with a real fitted pipeline and test valid and invalid inputs. Verify download and benchmark display. A second team member follows the README from a fresh clone.
- [ ] **All four** check their authored contributions, complete a practice presentation, and answer cross-role viva questions. Submit the report, repository and any other items on the course portal.
- [ ] **Optional, Ansh Rupavatia / Kabir Ahuja** verify cost assumptions, validation threshold selection, held-out policy comparisons and the memo if the extension ships.

