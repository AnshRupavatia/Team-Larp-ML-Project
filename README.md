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

The [data audit](reports/data_audit.md) documents the candidate datasets and leakage decisions. Home Credit is a conditional option. Its published table and key identify loan applications. Confirm course approval of that unit before claiming the dataset meets the borrower requirement. The target is the lender's payment-difficulty label.

Obtain `application_train.csv` through the [Home Credit competition data page](https://www.kaggle.com/c/home-credit-default-risk/data?select=application_train.csv), following the competition access terms. Keep the raw file and all row-level exports local.

```powershell
& $py -m src.data data/raw/application_train.csv --profile home_credit --output-dir artifacts/splits --features-out artifacts/feature_decisions.csv
& $py -m src.eda artifacts/splits/train_borrowers.csv --output artifacts/run/eda
& $py -m src.train --splits-dir artifacts/splits --output-dir artifacts/run --threads 2
$features = (Get-Content artifacts/run/run_metadata.json -Raw | ConvertFrom-Json).feature_cols
& $py -m src.slices fit artifacts/splits/train_borrowers.csv --income AMT_INCOME_TOTAL --features $features --output artifacts/run/slice_rules.json
& $py -m src.slices apply artifacts/splits/validation_borrowers.csv --rules artifacts/run/slice_rules.json --split validation --output artifacts/run/validation_slices.csv
& $py -m src.evaluate artifacts/run/predictions.csv --split validation --slices artifacts/run/validation_slices.csv --efficiency artifacts/run/efficiency.csv --output artifacts/run/validation
```

For the synthetic fixture, use `annual_inc` in place of `AMT_INCOME_TOTAL`. For a real run, record the source version and audit the resulting counts before training. Validation is used to choose the model and freeze settings, slices, and any optional policy thresholds.

## Held-out results and demo

If doing the optional extension, run the **fit** command in the [risk memo](reports/risk_memo.md) with `artifacts/run/predictions.csv` before scoring the test split.

```powershell
& $py -m src.score artifacts/splits/test_borrowers.csv --models-dir artifacts/run/models --metadata artifacts/run/run_metadata.json --manifest artifacts/splits/split_manifest.csv --split test --output artifacts/run/test_predictions.csv
& $py -m src.slices apply artifacts/splits/test_borrowers.csv --rules artifacts/run/slice_rules.json --split test --output artifacts/run/test_slices.csv
& $py -m src.evaluate artifacts/run/test_predictions.csv --split test --slices artifacts/run/test_slices.csv --efficiency artifacts/run/efficiency.csv --output artifacts/run/test
```

### Launch the demo with a frozen run

After setting up the Python environment, use the local run produced by the commands above. If reproducing the demo on a second machine, either rebuild the run there or copy only the trusted artifacts needed for the demo. The launcher expects `input_schema.json`, `run_metadata.json`, all seven fitted pipelines under `models/`, and the aggregate benchmark table at `test/metrics.csv`. Keep the raw data, split manifests, and row-level predictions on the machine used for training and evaluation.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\run_demo.ps1 -RunDir "artifacts/home-credit/run"
```

Omit `-RunDir` to use the repository's `artifacts/run`. An explicit relative path resolves from the directory where you run the command. The launcher uses the repository's `.venv` by default. If you installed the dependencies in another environment, pass its Python executable with `-Python`. For a synthetic or validation-only run without a held-out benchmark table, launch directly with `& $py -m streamlit run app.py` and set `$env:LOAN_ARTIFACTS` first if your run is outside `artifacts/run`.

Use `artifacts/run/test_predictions.csv` for the optional policy **compare** command. Keep run files in `artifacts/`. Add approved aggregate tables and figures, PCA retained variance, and interpretations to the [results report](reports/results.md). The app loads locally trained pipelines, offers a generated example and CSV upload, and displays downloadable scores and the benchmark results.

To reproduce the timing sensitivity and missed-versus-caught tables, run `python -m src.review_evidence artifacts/home-credit artifacts/home-credit/review` with the completed Home Credit run. The run root must contain both `splits/` and `run/`. For the course presentation, use the [demo and viva rehearsal](reports/demo_viva.md).
