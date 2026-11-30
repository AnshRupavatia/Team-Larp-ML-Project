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

The synthetic scores test plumbing and should be labeled as synthetic if shown.

## Launch the demo with a frozen run

Use the trusted run copied into `models/primary/` on this machine. On another machine, rebuild it or copy only the schema, saved models, settings, and aggregate metrics listed in [the model inventory](../models/README.md).

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\run_demo.ps1
```

The launcher validates the full run and starts `app/app.py`. Pass `-RunDir` for another trusted run and `-Python` to select another environment. You can also run `python -m streamlit run app/app.py` with the default model directory, or set `LOAN_ARTIFACTS` to override it. Open the local URL printed by Streamlit.

## Archived outputs

The original ignored runs remain available under `artifacts/` on the original machine. The new home for local fitted runs is `models/`. `make clean` archives only default reproduction outputs under the ignored `archive/local/` directory. Use [the presentation walkthrough](demo_viva.md) for the demo order.
