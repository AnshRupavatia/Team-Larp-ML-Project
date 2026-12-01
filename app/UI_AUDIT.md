# UI audit

Baseline: `b27b033`, Streamlit and the saved audited Home Credit bundle.

| Area | Observed behaviour | Redesign target |
| --- | --- | --- |
| Navigation | A single vertical page interleaves single-row inputs, uploads, output, and model evaluation. | Separate workspaces for scoring, comparison, and evidence. |
| Inputs | Four editable example fields. Missing values reach the fitted preprocessing pipeline. Numeric validation is clearer for CSV structure than for field meaning. | Group loan, borrower, and bureau fields. Document the defaults, accepted ranges, and missing handling. |
| Predictions | Real joblib pipelines show the score, threshold flag, and a binary risk label. Model comparison and local explanations are optional. | Put the risk score and explanation next to the form. Keep the binary flag exact and label any descriptive tiers separately. |
| Batch | A CSV upload scores automatically and can be downloaded. Large submissions have no progress or summary. | Add progress, validation, a score distribution, and a full CSV download. |
| Benchmarks | Nine rows and static ROC/confusion plots below the scoring controls. | Make held-out ranking, confusion matrices, calibration, and efficiency easy to find. |
| Policy | A validation cost readout changes at the selected cutoff and ratio. | Show the whole validation curve and distinguish the frozen threshold and held-out comparisons. |
| Presentation | Default styling, minimal section hierarchy, and wide tables whose rightmost columns can require horizontal scrolling. | Use a light theme, clear card hierarchy, consistent chart labels, and a stacked mobile layout. |
| Performance | Joblib loading already caches by timestamp. Scoring and explanations can rerun after unrelated widget changes. | Keep prediction state per session and cache immutable evidence. |
