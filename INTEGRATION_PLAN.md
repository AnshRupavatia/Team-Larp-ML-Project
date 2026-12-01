# UI integration plan

Base `b27b033` (`main`, also tagged `pre-ui-integration`). Source `origin/ansh_frontend` at `91101d6`. The merge base equals the base, so `main` has no newer app or modelling changes after the branches diverged.

| Source diff path | Category | Decision and reason |
| --- | --- | --- |
| `README.md` | Shared | Transplant the Run the UI section and point it to current screenshots. Preserve the rest of main's README. |
| `app/.streamlit/config.toml` | UI | Take the RiskLens theme loaded by the launcher. |
| `app/UI_AUDIT.md` | UI | Take the baseline audit. |
| `app/UI_CHANGELOG.md` | UI | Take the implementation record and correct the backup and test references. |
| `app/analytics.py` | UI | Take benchmark, policy, explanation, and methodology views. |
| `app/app.py` | UI | Take routing, scoring entry point, and legacy suite compatibility. |
| `app/assets/risklens.svg` | UI | Take the wordmark. |
| `app/assets/style.css` | UI | Take the application stylesheet. |
| `app/charts.py` | UI | Take the shared interactive Plotly charts. |
| `app/components.py` | UI | Take scoring, explanation and CSV workflows. |
| `app/diagnostics.py` | UI | Take data, efficiency and error-analysis views. |
| `app/launch.py` | UI | Take the themed launcher. |
| `app/services.py` | UI | Take the schema, cached evidence and inference adapters. |
| `archive/app_old/__init__.py` | Backup | Keep the original initializer by moving main's app tree to `archive/app_before_redesign`. |
| `archive/app_old/app.py` | Backup | Use main's own original entry point in the same archive. |
| `archive/app_old/assets/.gitkeep` | Backup | Keep main's asset placeholder in the same archive. |
| `docs/figures_for_report/ui_about.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_assessment.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_batch.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_explainability.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_local_explanation.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_overview.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_performance.png` | UI | Take, then refresh from the integrated app. |
| `docs/figures_for_report/ui_policy.png` | UI | Take, then refresh from the integrated app. |
| `requirements.txt` | Shared | Append only `plotly==7.2.0`, the chart dependency. Keep every existing pin. |
| `tests/check_hybrid_preview.py` | UI tests | Take the nine-page browser check. |
| `tests/check_redesigned_ui.py` | UI tests | Take the end-to-end scoring and CSV checks. |
| `tests/test_hybrid_charts.py` | UI tests | Take aggregation and chart regression tests. |
| `tests/test_ui_services.py` | UI tests | Take scoring, CSV, policy, and explanation tests. |

The source diff has no modelling, dataset, result, notebook, rubric, report, or viva paths. Keep all of main’s existing tests and modelling code. Restore the unchanged `app/__init__.py` and asset placeholder after the archive move.

Point main’s existing screenshot checker at its archived entry point so the commands for reproducing the report still exercise the original interface. Keep RiskLens evidence in `docs/figures_for_report`, including captures of the new Data & PCA, Efficiency, and Error analysis views. Add `tests/test_ui_integration.py` to check schema order, the report headlines, and five-row score parity against main’s source scorer. Verify the release against the existing model bundle and prepared splits using a fresh environment. Record the acceptance results and local merge and rollback commands in `INTEGRATION_REPORT.md`.
