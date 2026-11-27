# Demo and viva rehearsal

## Demo order

1. **Utkarsh** explains the Home Credit label, source, sample, application-level ID and the unresolved borrower requirement. Show the [data audit](data_audit.md) and explain the timing sensitivity check.
2. **Vraj** explains the three data splits, the seven pipelines, and how PCA kept 74 of 268 encoded dimensions. Compare the PCA result with the Logistic Regression reference.
3. **Ansh** presents validation selection, test AUC and AP, the 0.50 confusion counts, and the 10:1 policy trade-off. Show the [benchmark and error analysis](results.md).
4. **Kabir** starts Streamlit from the [README](../README.md), chooses XGBoost, downloads the example CSV, and scores two rows. Open the downloaded scores, confirm the row count, and show the message for a CSV with a missing or malformed column.

On the machine holding the prepared Home Credit artifacts, use the frozen-run launcher command in the [README](../README.md#launch-the-demo-with-a-frozen-run). On a second machine, follow the README setup and point the launcher at a local copy of the same frozen run.

## Questions every member should be able to answer

- What does the adverse label measure? Why does a unique application ID leave repeat applicants unresolved?
- Which parts of preprocessing were fit on training only? What changes when the six timing-uncertain fields are removed?
- Why do ROC AUC and average precision help here? Why did 0.50 catch just 18 adverse cases despite XGBoost ranking the cases reasonably well?
- How was the alternative cutoff chosen without using test results? What would 3,206 false declines imply in the illustrative 10:1 scenario?
- What did each teammate implement, and how does an uploaded row reach a saved pipeline?

## Submission blocker

Ask the instructor whether unique Home Credit applications satisfy the course's one-row-per-borrower rule. Record the answer in the data audit. If the course requires a person-level key, the current file alone cannot satisfy that requirement.
