# Saved pipelines

Fitted files are local and ignored by Git. Keep one run together so the input schema, fitted preprocessing and model, metadata, and benchmark table match.

The final report uses `models/audited/`. Generate it with the [audited training and evaluation commands](../README.md#reproduce-the-final-run), then pass that directory to the [app launcher](../README.md#run-the-ui). Its nine pipelines include the seven below plus `lightgbm` and `catboost`. It also contains the frozen validation policies, cost grid, test metrics, and plots displayed in the UI.

The earlier benchmark uses the following bundle.

```text
models/primary/
├── input_schema.json
├── run_metadata.json
├── models/
│   └── <model_id>.joblib
└── test/metrics.csv
```

| Model ID | Fitted pipeline |
| --- | --- |
| `pca_logistic` | Shared preprocessing, PCA, Logistic Regression |
| `decision_tree` | Shared preprocessing and Decision Tree |
| `random_forest` | Shared preprocessing and Random Forest |
| `adaboost` | Shared preprocessing and AdaBoost |
| `gradient_boosting` | Shared preprocessing and Gradient Boosting |
| `xgboost` | Shared preprocessing and XGBoost |
| `logistic_reference` | Shared preprocessing and Logistic Regression without PCA |

The primary run fits on the project's training split after the existing Home Credit feature exclusions. See the [model definitions](../src/loan_default/models.py) and [report](../results/results.md) for settings and performance. The verified runtime uses Python 3.12, joblib 1.6.0, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, and XGBoost 3.4.1, matching the [pinned dependencies](../requirements.txt).

Copy these files from the existing trusted frozen run, point the app at that run with `LOAN_ARTIFACTS`, or regenerate in a separate directory using the [runbook](../docs/REPRODUCTION.md). Only load trusted joblib files. Earlier PCA artifacts refer to `src.models.AdaptivePCA`; the editable package includes a compatibility import so those artifacts can load with no change to their contents.
