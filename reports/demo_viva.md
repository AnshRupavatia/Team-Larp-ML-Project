# Demo and viva rehearsal

## Demo order

1. **Utkarsh** explains the Home Credit label, source, sample, application-level ID and reported professor approval. Show the [data audit](data_audit.md) and explain the timing sensitivity check.
2. **Vraj** explains the three data splits and seven pipelines. Use the results report to compare PCA dimensionality, retained variance and performance with the Logistic Regression reference.
3. **Ansh** presents validation selection, test AUC and AP, the 0.50 confusion counts, and the 10:1 policy trade-off. Show the [benchmark and error analysis](results.md).
4. **Kabir** starts Streamlit from the [README](../README.md), chooses the validation-selected model, downloads the example CSV, and scores two rows. Open the downloaded scores, confirm the row count, and show the message for a CSV with a missing or malformed column.

Use the frozen-run launcher command in the [README](../README.md#launch-the-demo-with-a-frozen-run). On a second machine, rebuild the run or copy only the model, schema, settings, and aggregate benchmark files listed there.

## Questions every member should be able to answer

- What does the adverse label measure? Why does a unique application ID leave repeat applicants unresolved?
- Which parts of preprocessing were fit on training only? What changes when the six timing-uncertain fields are removed?
- Why do ROC AUC and average precision help here? What happened to recall at the 0.50 threshold?
- How was the alternative cutoff chosen without using test results? What is the trade-off between missed adverse cases and false declines in the 10:1 scenario?
- What did each teammate implement, and how does an uploaded row reach a saved pipeline?

## Dataset approval

Kabir reported professor approval of the Home Credit dataset on 28 November 2026. Explain that the analysis uses unique applications and the file cannot identify repeat applicants. The approval does not establish the timing of individual predictor fields.
