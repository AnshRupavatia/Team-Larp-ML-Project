# Earlier benchmark reproduction runbook

This runbook reproduces the earlier seven-model Home Credit run and the synthetic smoke workflow. The final nine-model run has separate [training and evaluation commands](../README.md#reproduce-the-final-run). Both use the labeled raw file at `data/raw/application_train.csv`. Data downloads and model binaries remain local. [Data guide](../data/README_DATA.md) · [Model inventory](../models/README.md)

## Full local reproduction

PowerShell from the repository root after the editable install:

```powershell
$py = ".venv/Scripts/python.exe"
$splits = "data/processed/primary"
$run = "models/reproduced"
& $py -m loan_default.data data/raw/application_train.csv --profile home_credit --output-dir $splits --features-out "$splits/feature_decisions.csv"
& $py -m loan_default.analysis.eda "$splits/train_borrowers.csv"
& $py -m loan_default.train --splits-dir $splits --output-dir $run --threads 2
& $py scripts/run_evaluation.py --profile home_credit --splits $splits --run $run
& $py -m loan_default.analysis.review_evidence . "$run/review" --splits-dir $splits --run-dir $run
```

Equivalent Make targets are `make data`, `make train`, and `make evaluate`. The evaluation wrapper calls the original CLIs in order: fit error groups on training, evaluate validation, freeze cost thresholds on validation, score the test split using saved models, and write the test metrics and cost comparison. Disk outputs go to ignored local paths, and the [published figures and tables](../results/results.md) stay unchanged. The main training run writes schema and fitted pipelines together.

## Synthetic smoke run

The existing synthetic fixture can exercise the whole workflow without downloading lender data:

```powershell
$py = ".venv/Scripts/python.exe"
$splits = "data/processed/smoke"
$run = "models/smoke"
& $py -m loan_default.data tests/fixtures/synthetic_loans.csv --profile lendingclub --min-borrowers 50 --min-features 1 --output-dir $splits
& $py -m loan_default.train --splits-dir $splits --output-dir $run --threads 1
& $py scripts/run_evaluation.py --profile lendingclub --splits $splits --run $run
& $py scripts/run_app.py --run $run
```

The synthetic fixture checks the execution path. The reported benchmark uses Home Credit.

## Launch a saved run

Use the trusted run copied into `models/primary/` on this machine. On another machine, rebuild it or copy only the schema, saved models, settings, and aggregate metrics listed in [the model inventory](../models/README.md).

```powershell
& $py -m app.launch --run models/primary
```

Open the local URL printed by Streamlit. Use `models/audited` for the final nine-model RiskLens interface. [Streamlit launch instructions](../README.md#run-the-ui)
