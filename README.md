# Team Larp · Loan risk benchmarking

Read the [implementation plan](IMPLEMENTATION_PLAN.md), [course rubric](ML%20project.pdf), and [topic brief](Topic5_Loan_Default_Prediction.pdf). The team compares six required benchmarks and a paired Logistic Regression reference.

## Set up and test

Use Python 3.12. In PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests
$py = ".venv\Scripts\python.exe"
```

The tests use synthetic data. To run the same pipeline for a demo without the real CSV, use the fixture with the `lendingclub` profile and `--min-borrowers 50 --min-features 1` in the data command below. Keep synthetic outputs clearly labeled.

## Prepare and train

The [data audit](reports/data_audit.md) documents the candidate datasets and leakage decisions. Kabir reported professor approval of the Home Credit dataset on 28 November 2026. Its published table and key identify loan applications, and repeat applicants cannot be identified. The target is the lender's payment-difficulty label.

Obtain `application_train.csv` through the [Home Credit competition data page](https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv), following the competition access terms. Keep the raw file and all row-level exports local.

The Home Credit profile excludes six fields with unverified availability before the lending decision. Use the 114-feature primary run for the demo and results. The previous 120-feature run is a retrospective comparison.

```powershell
$root = "artifacts/home-credit-predecision"
$splits = "$root/splits"
$run = "$root/run"
& $py -m src.data data/raw/application_train.csv --profile home_credit --output-dir $splits --features-out "$root/feature_decisions.csv"
& $py -m src.eda "$splits/train_borrowers.csv" --output "$run/eda"
& $py -m src.train --splits-dir $splits --output-dir $run --threads 2
$features = (Get-Content "$run/run_metadata.json" -Raw | ConvertFrom-Json).feature_cols
& $py -m src.slices fit "$splits/train_borrowers.csv" --income AMT_INCOME_TOTAL --features $features --output "$run/slice_rules.json"
& $py -m src.slices apply "$splits/validation_borrowers.csv" --rules "$run/slice_rules.json" --split validation --output "$run/validation_slices.csv"
& $py -m src.evaluate "$run/predictions.csv" --split validation --slices "$run/validation_slices.csv" --efficiency "$run/efficiency.csv" --output "$run/validation"
```

For the synthetic fixture, use `annual_inc` in place of `AMT_INCOME_TOTAL`. For a real run, record the source version and audit the resulting counts before training. Validation is used to choose the model and freeze settings, slices, and any optional policy thresholds.

## Held-out results and demo

If doing the optional extension, run the **fit** command in the [risk memo](reports/risk_memo.md) before scoring the test split.

```powershell
& $py -m src.score "$splits/test_borrowers.csv" --models-dir "$run/models" --metadata "$run/run_metadata.json" --manifest "$splits/split_manifest.csv" --split test --output "$run/test_predictions.csv"
& $py -m src.slices apply "$splits/test_borrowers.csv" --rules "$run/slice_rules.json" --split test --output "$run/test_slices.csv"
& $py -m src.evaluate "$run/test_predictions.csv" --split test --slices "$run/test_slices.csv" --efficiency "$run/efficiency.csv" --output "$run/test"
```

### Launch the demo with a frozen run

After setting up the Python environment, use the local run produced by the commands above. If reproducing the demo on a second machine, either rebuild the run there or copy only the trusted artifacts needed for the demo. The launcher expects `input_schema.json`, `run_metadata.json`, all seven fitted pipelines under `models/`, and the aggregate benchmark table at `test/metrics.csv`. Keep the raw data, split manifests, and row-level predictions on the machine used for training and evaluation.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\run_demo.ps1 -RunDir "artifacts/home-credit-predecision/run"
```

Omit `-RunDir` to use the repository's `artifacts/run`. An explicit relative path resolves from the directory where you run the command. The launcher uses the repository's `.venv` by default. If you installed the dependencies in another environment, pass its Python executable with `-Python`. For a synthetic or validation-only run without a held-out benchmark table, launch directly with `& $py -m streamlit run app.py` and set `$env:LOAN_ARTIFACTS` first if your run is outside `artifacts/run`.

Use the **compare** command in the [risk memo](reports/risk_memo.md) after test scoring. Keep run files in `artifacts/`. Add approved aggregate tables and figures, PCA retained variance, and interpretations to the [results report](reports/results.md). The app loads locally trained pipelines, offers a generated example and CSV upload, and displays downloadable scores and the benchmark results.

To reproduce the missed-versus-caught table, run `python -m src.review_evidence artifacts/home-credit-predecision artifacts/home-credit-predecision/review` after completing the policy comparison. The run root must contain both `splits/` and `run/`. Add `--retrospective-run artifacts/home-credit/run` if you have the archived 120-feature run and want to regenerate the timing comparison. For the presentation, use the [demo and viva rehearsal](reports/demo_viva.md).
