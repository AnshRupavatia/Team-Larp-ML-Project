# Loan default benchmark results

This report is ready for the first real model exports. Dataset selection, borrower counts and leakage decisions will be recorded in `data_audit.md`. The evaluation smoke test uses synthetic exports to check the interfaces.

## Reproduce the evaluation

Install `requirements-evaluation.txt` and run `python -m unittest discover -s tests -p test_evaluate.py` for the fixture check. With the team's validation predictions, run:

```powershell
python -m src.evaluate artifacts/predictions.csv --split validation --output artifacts/evaluation/validation
```

The input contains `model_id,split,borrower_id,y_true,score,threshold,y_pred`. Use one row per model and borrower in the selected split and apply `score >= threshold` for the predicted label. All seven fitted benchmarks must score the same borrowers.

After freezing the choices on validation, use `--split test` and a separate output directory. For the full report, pass `--slices artifacts/slices.csv` and `--efficiency artifacts/efficiency.csv`. The slice file uses `borrower_id,split,slice_name,slice_value`, one label per borrower for each preselected slice. The efficiency export uses `model_id,fit_seconds,inference_ms_per_1000,model_size_mib,machine,threads`. Record the same hardware and thread budget and time repeated warm predictions over identical rows.

## Freeze the error analysis groups

Use a borrower export with `borrower_id`, `split` and the approved model inputs after sentinel cleanup and before imputation. The column names below are examples. Pass the complete approved model input list to `--features`.

```powershell
python -m src.slices fit artifacts/train_borrowers.csv --income income --features income loan_amount employment_type --output artifacts/slice_rules.json
python -m src.slices apply artifacts/validation_borrowers.csv --rules artifacts/slice_rules.json --split validation --output artifacts/validation_slices.csv
```

The rules use the one-third and two-thirds quantiles of observed training income, with a separate group for missing income. Missingness groups count approved inputs with no value and use fixed thresholds of zero, up to 10%, and over 10%. Check group sizes on validation and record the frozen rules before opening test results. Use the same rules with `--split test` to generate test assignments. Check that all borrowers in the prediction export have group assignments. Report group counts and flag rates with small outcome denominators.

## Benchmark and selected analyses

- **Model comparison.** Pending frozen outputs. Report ROC AUC, average precision, F1 and confusion counts. Compare the PCA pipeline to the paired Logistic Regression reference and record retained variance.
- **B. Data and prediction visualization.** Pending EDA and test plots. Compare the ROC curves, precision–recall curves and observed adverse rates by score band.
- **C. Model efficiency.** Pending timing exports. Compare the performance, fit time, inference time and serialized size of every pipeline.
- **E. Error analysis.** Pending test predictions and the frozen slice definitions. Report which models miss adverse cases or wrongly flag non-adverse cases and give group denominators.
