# RiskLens redesign

The redesign uses the audited joblib bundle under `models/audited` and published evidence under `results/audited`. The original Streamlit files are in `archive/app_before_redesign`.

## Hybrid preview

The hybrid keeps the RiskLens layout and adapts the interactive analysis patterns from Vraj's frontend. **Data & PCA** adds class balance, interactive training distributions, a correlation heatmap, and PCA variance. **Model performance** adds interactive ranking curves, outcome score distributions, and a Pareto frontier based on the published resource measurements. **Error analysis** adds a dedicated all-model comparison, subgroup rates, and overlap matrices. The published review cutoffs are the default. The sidebar cutoff is available as a separate exploratory view when the local holdout files are present.

| Workspace | Rubric evidence |
| --- | --- |
| Overview | Shows the published held-out leader, ROC AUC, cohort size, and retained feature count. It also names the separate validation-selected model. |
| Risk assessment | Runs the actual pipeline on entered or example values. Supports nine-model selection and comparison, missing inputs, reset, threshold flags, downloads, and local explanations. |
| Batch scoring | Validates CSV schema and numeric inputs, scores the selected pipeline in batches, and exports every score and flag. Includes first-row comparison and explanation. |
| Model performance | Shows benchmark metrics, ROC and precision–recall curves, confusion matrices at the published cutoff, calibration and efficiency. |
| Cost-sensitive policy | Uses the saved validation grid and exact frozen cutoffs. Reports the four held-out policies and cutoff sensitivity by ratio. |
| Explainability | Shows weights or native importances for the fitted models. XGBoost uses the published TreeSHAP summary. Other models use grouped Shapley attributions on a seeded local holdout sample when available. |
| About & methodology | Explains the source, cohort, leakage controls, evaluation and responsible-use limits, with repository and report links. |

The Low, Medium, and High badges are display tiers. The model’s raw score and the exact binary flag retain their original meaning. The extra 10-percentage-point band adds an illustrative decline suggestion. Local non-XGBoost explanations are one-at-a-time changes relative to the example values. The global grouped Shapley summary is labelled separately from the published XGBoost TreeSHAP evidence.

## Verification

The scoring and analytical browser checks are maintained in `tests/check_redesigned_ui.py` and `tests/check_hybrid_preview.py`. The original browser check remains available for regenerating the report's original screenshots. Current integrated results are recorded in [the integration report](../INTEGRATION_REPORT.md). Screenshots are in `docs/figures_for_report`.

## Run

```powershell
& .venv/Scripts/python.exe -m app.launch --run models/audited
```

The screenshot checker uses Playwright from the existing report requirements. Run it from the repository root.

```powershell
& .venv/Scripts/python.exe tests/check_redesigned_ui.py --browser 'C:/Program Files/Google/Chrome/Application/chrome.exe'
```

## Check the local preview

With the hybrid running on port 8502, verify the additional analytical views from the repository root:

```powershell
& .venv/Scripts/python.exe tests/check_hybrid_preview.py --browser 'C:/Program Files/Google/Chrome/Application/chrome.exe'
```
