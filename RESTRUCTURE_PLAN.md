# Restructure plan and inventory

Snapshot: `pre-restructure-backup` (`896d224`) on `restructure/project-layout`. `main` stays at `8653df0`. The snapshot includes the existing viva guide edit and submission checklist. The separately cloned `Team-Larp-ML-Project/` directory is outside this Git worktree's scope and remains in place.

## Tracked files

Here is the complete tracked inventory from the snapshot, including files that stay in place. The full local file inventory with category and byte count, including ignored files and the nested clone but excluding Git internals, is in `workspace_inventory.tsv` next to the local backup. Both files contain local paths or data and remain off Git.

| Old path | New path | Category | Reason |
| --- | --- | --- | --- |
| `.gitignore` | `.gitignore` | config/environment | Retain at current path. |
| `IMPLEMENTATION_PLAN.md` | `archive/IMPLEMENTATION_PLAN.md` | report/document | Preserve historical planning and submission notes. |
| `ML project.pdf` | `docs/rubric/ML_project.pdf` | rubric/brief PDF | Group course source documents. |
| `README.md` | `docs/REPRODUCTION.md` | report/document | Preserve detailed instructions in a runbook; create a short root README. |
| `REMAINING_TASKS.md` | `archive/REMAINING_TASKS.md` | report/document | Preserve historical planning and submission notes. |
| `Topic5_Loan_Default_Prediction.pdf` | `docs/rubric/Topic5_Loan_Default_Prediction.pdf` | rubric/brief PDF | Group course source documents. |
| `app.py` | `app/app.py` | UI/app code | Group demo code under app. |
| `reports/data_audit.md` | `data/README_DATA.md` | report/document | Co-locate source, provenance, and split audit. |
| `reports/demo_viva.md` | `docs/demo_viva.md` | report/document | Keep presentation instructions in docs. |
| `reports/feature_decisions.csv` | `results/tables/feature_decisions.csv` | report/document | Group audit tables with result tables. |
| `reports/figures/eda/categorical_default_rates.png` | `results/figures/eda/categorical_default_rates.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/eda/class_balance.png` | `results/figures/eda/class_balance.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/eda/eda_summary.json` | `results/metrics/eda_summary.json` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/eda/feature_distributions.png` | `results/figures/eda/feature_distributions.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/eda/missingness_by_class.png` | `results/figures/eda/missingness_by_class.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/eda/missingness_summary.csv` | `results/tables/missingness_summary.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/adverse_case_comparison.csv` | `results/tables/adverse_case_comparison.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/efficiency.png` | `results/figures/evaluation/efficiency.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/evaluation/pca_variance.csv` | `results/tables/pca_variance.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/precision_recall.png` | `results/figures/evaluation/precision_recall.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/evaluation/roc.png` | `results/figures/evaluation/roc.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/evaluation/score_bands.png` | `results/figures/evaluation/score_bands.png` | figure/plot | Group published plots without altering bytes. |
| `reports/figures/evaluation/slice_errors.csv` | `results/tables/slice_errors.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/test_metrics.csv` | `results/metrics/test_metrics.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/test_policy_costs.csv` | `results/tables/test_policy_costs.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/timing_sensitivity.csv` | `results/tables/timing_sensitivity.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/figures/evaluation/validation_metrics.csv` | `results/metrics/validation_metrics.csv` | saved model/artifact | Group aggregate result exports without altering bytes. |
| `reports/results.md` | `results/results.md` | report/document | Preserve analysis and memo alongside existing evidence; relink moved files. |
| `reports/risk_memo.md` | `results/risk_memo.md` | report/document | Preserve analysis and memo alongside existing evidence; relink moved files. |
| `requirements-evaluation.txt` | `archive/requirements-evaluation.txt` | config/environment | Unified verified requirements supersede this subset. |
| `requirements.txt` | `requirements.txt` | config/environment | Retain at current path. |
| `scripts/run_demo.ps1` | `scripts/run_demo.ps1` | UI/app code | Keep launcher; update its app and model paths. |
| `src/cost_policy.py` | `src/loan_default/cost_sensitive.py` | python script | Place reusable implementation in the installable package. |
| `src/data.py` | `src/loan_default/data.py` | python script | Place reusable implementation in the installable package. |
| `src/eda.py` | `src/loan_default/analysis/eda.py` | python script | Place reusable implementation in the installable package. |
| `src/evaluate.py` | `src/loan_default/evaluate.py` | python script | Place reusable implementation in the installable package. |
| `src/models.py` | `src/loan_default/models.py` | python script | Place reusable implementation in the installable package. |
| `src/preprocess.py` | `src/loan_default/preprocessing.py` | python script | Place reusable implementation in the installable package. |
| `src/review_evidence.py` | `src/loan_default/analysis/review_evidence.py` | python script | Place reusable implementation in the installable package. |
| `src/score.py` | `src/loan_default/score.py` | python script | Place reusable implementation in the installable package. |
| `src/slices.py` | `src/loan_default/analysis/slices.py` | python script | Place reusable implementation in the installable package. |
| `src/train.py` | `src/loan_default/train.py` | python script | Place reusable implementation in the installable package. |
| `tests/fixtures/synthetic_loans.csv` | `tests/fixtures/synthetic_loans.csv` | processed data | Preserve existing committed synthetic fixture. |
| `tests/test_app_csv.py` | `tests/test_app_csv.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_cost_policy.py` | `tests/test_cost_policy.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_data.py` | `tests/test_data.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_evaluate.py` | `tests/test_evaluate.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_models_train.py` | `tests/test_models_train.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_preprocess.py` | `tests/test_preprocess.py` | python script | Keep tests in place and update imports and entry paths. |
| `tests/test_slices.py` | `tests/test_slices.py` | python script | Keep tests in place and update imports and entry paths. |

## Local files, checks, and exceptions

| Existing path or class | Treatment |
| --- | --- |
| `data/raw/application_train.csv` | Original lender data, stays in place and ignored. No additional real sample is committed. The tracked test fixture is synthetic. |
| `application_train.csv.zip` | Ignored dataset delivery copy. Move to the ignored `archive/local/` area after backup. |
| `artifacts/home-credit-predecision/` | Existing primary run. Copy only the seven fitted models, schema, run metadata, and aggregate benchmark tables into the ignored `models/primary/` layout for the live demo. Retain the original run for old launch commands and unchanged comparison evidence. |
| `artifacts/home-credit/` and `artifacts/integration-smoke/` | Retain as ignored retrospective and smoke-run history. They contain row-level exports. The primary scored splits can be copied to ignored `data/processed/primary/` while preserving the old run. |
| `.venv/`, bytecode, and test caches | Already ignored and untracked. Leave machine-specific environments and caches in place. |
| `Team-Larp-ML-Project/` | Independent nested checkout, left untouched and excluded from the outer repo. |
| Tracked notebooks, Conda, checkpoint dirs, model binaries, OS junk | None found. Create an empty `notebooks/` placeholder. The existing workflow uses CLI modules; no notebook executions or extra model variants are introduced. |
| Large files | The workspace contains ignored raw data and generated split and prediction exports. No tracked files over 50 MB were found. See the separate inventory for full byte counts. |
| Local paths and secrets | No tracked matches for the checked personal path, cloud-drive path, private-key, or token patterns. Kaggle is a documented source, not a runtime dependency or credential. |
| Final report | Leave `docs/report/` empty as requested. The existing evaluation report and risk memo remain in `results/`. |
| Fitted models | Earlier joblib files reference `src.models.AdaptivePCA`. Keep a small import shim for that path, verify old artifacts without reserializing them, and use `loan_default` for new commands. |
| Absent model and analysis families | LightGBM, CatBoost, SHAP, feature-explanation modules, and notebook-based calibration were not implemented. Do not add fake or unused modules or dependencies. Existing cost simulation and analysis logic are retained. |

## Execution order

1. Complete and CRC-check the external backup, then apply the tracked moves with `git mv`.
2. Move reusable code into the editable package and centralize path and shared constants. Adjust imports, test entry points, the launcher, and documentation links. Preserve learned models and aggregate results byte for byte.
3. Add the requested support files and empty folders. Use a fresh environment to test editable install, the synthetic test suite, saved-model scoring and the real app. Compare the tracked result files and original held-out predictions.

## Verification and release notes

- The external ZIP passed CRC verification for 22,237 files. The adjacent local inventory contains 21,962 non-Git file entries. The ZIP and inventory stay on the original machine.
- A fresh Python 3.12 environment installed the original pinned requirements and the editable package. `pip check` passed and the verified runtime pins matched `requirements.txt`, so the dependency file did not change.
- `pytest -q`: 22 passed and 4 subtests passed. The CLI data, train, and evaluation workflow passed on the existing synthetic fixture. No notebooks were present to run. GNU Make was not available on the verification machine, so the equivalent commands were run directly.
- The relocated Streamlit entry point started and Gradient Boosting scored a generated example. An original PCA model also deserialized outside the repo using the installed compatibility alias.
- Replaying the raw input reproduced byte-identical train, validation, test, manifest and audit exports. Frozen model hashes matched. Replaying 126,000 held-out scores matched all threshold flags and confusion counts. The largest per-row difference was approximately 5.55e-17 for Random Forest. Published test ROC AUC and AP matched exactly.
- All 17 published figure and aggregate result blobs matched the snapshot. Document links resolve. No reachable Git blob exceeded 50 MB, and the scanned text showed no candidate secret or personal path.
- `archive/` contains the former implementation plan, completed-task checklist, and superseded evaluation requirements. The ignored `archive/local/` contains the original dataset delivery ZIP. `docs/report/` is still reserved for the later report pass.
