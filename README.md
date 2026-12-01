# Topic 5 — Predicting Loan Defaults

Team Larp benchmarks nine supervised pipelines on 120,000 Home Credit loan applications and serves the fitted pipelines through Streamlit.

[Final report (PDF)](docs/report/REPORT.pdf) · [Run the app](#run-the-ui)

## Problem statement

Rank applications by payment-difficulty risk using the application snapshot. The declared analyses are B (visualization), C (efficiency) and E (errors). The benchmark adds an illustrative lending-cost study, calibration, XGBoost TreeSHAP and income-band error diagnostics. [Topic brief](docs/rubric/Topic5_Loan_Default_Prediction.pdf) · [Marking scheme](docs/rubric/ML_project.pdf)

## Dataset

Sign in to Kaggle, accept the competition rules and place the unmodified `application_train.csv` at `data/raw/application_train.csv`. The expected file has 307,511 rows and 122 columns. The TA approved unique application records for this project. The application key cannot identify repeat applicants. [Dataset download](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [Data guide](data/README_DATA.md)

## Project structure

```text
app/                         Streamlit entry point and assets
data/                        Source guide, raw data, and generated splits
docs/report/                 Report in Markdown, Word and PDF, plus the risk memo
docs/rubric/                 Original course PDFs
models/audited/              Generated nine-pipeline bundle (local, gitignored)
notebooks/                   Reserved for notebooks; current workflow uses CLIs
results/audited/             Published aggregate metrics, tables and analysis figures
docs/figures_for_report/     RiskLens screenshots
results/                     Earlier seven-model course evidence
scripts/                     App launch, browser QA and report export
src/loan_default/            Installable benchmark package
tests/                       Existing suite, synthetic fixture, and layout checks
```

## Setup

Use Python 3.12. On Windows, run the following from the repository root. The first branch supports the standard per-user install even when `python` resolves to the Microsoft Store alias.

```powershell
$python312 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
if (Test-Path -LiteralPath $python312) {
    & $python312 -m venv .venv
} else {
    py -3.12 -m venv .venv
}
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install -e ".[test]"
& $py -m pytest -q
```

The tests that require saved bundles or holdout scores skip until you generate those local artifacts.

On Linux or macOS, run the equivalent setup with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

Use `.venv/bin/python` in place of `& $py` for the commands below.

## Reproduce the final run

From the repository root and with the real CSV in place, run these in order. Training creates the stratified splits, tunes the models on training folds and builds the frozen bundle. Evaluation freezes the ranking choice, policies and calibration on validation before scoring the holdout.

```powershell
& $py -m loan_default.audit_train
& $py -m loan_default.audit_evaluate --output artifacts/reproduced-results
```

Training and evaluation generate the local bundle under `models/audited/`. Reproduced aggregate tables go to `artifacts/reproduced-results/`. The source CSV, prepared splits, and fitted model binaries are local. [Windows reproduction runbook](docs/REPRODUCTION.md)

## Run the UI

After training and evaluating the audited bundle, start RiskLens from the repository root. The launcher loads the project’s light Streamlit theme.

```powershell
& $py -m app.launch --run models/audited
```

Open the local URL printed by Streamlit. Choose **Risk assessment** to score the example or enter an application, and use the sidebar to switch models or thresholds. Open **Why this prediction?** for a local explanation or compare all nine scores. **Batch scoring** provides the input template, upload and results download.

Use **Data & PCA** for training distributions, correlations and PCA variance. **Model performance** shows ranking, confusion, calibration and the efficiency frontier. **Error analysis** shows subgroup and all-model errors at published or exploratory thresholds. **Cost-sensitive policy** shows the frozen validation cutoffs and held-out policy results.

On Windows, `run.ps1` provides the same launcher. From the repository root, run `powershell -NoProfile -ExecutionPolicy RemoteSigned -File ".\run.ps1"`.

![RiskLens overview](docs/figures_for_report/ui_overview.png)

![RiskLens error analysis](docs/figures_for_report/ui_errors.png)

## Results summary

Logistic regression was selected by validation ROC AUC (0.6683). LightGBM led held-out ROC AUC (0.6807) and average precision (0.1642) against an 0.0807 adverse rate. A shared 0.50 cutoff caught zero adverse cases. The logistic cutoff of 0.0961, frozen on validation under the 10:1 cost assumption, caught 779 of 1,453 adverse test cases and reduced simulated cost from 807.22 to 627.67 units per thousand applications. [Final metrics](results/audited/tables/test_metrics.csv) · [Policy evidence](results/audited/tables/policies.csv)

## Report

- [PDF](docs/report/REPORT.pdf) · [Word](docs/report/REPORT.docx) · [Markdown](docs/report/REPORT.md)
- [Risk memo](docs/report/HEAD_OF_RISK.md)

The report exports can be rebuilt from Markdown with the optional report requirements and Playwright Chromium.

```powershell
& $py -m pip install -r requirements-report.txt
& $py -m playwright install chromium
& $py -m scripts.export_report docs/report/REPORT.md
```

## Team members

| Member | Roll number |
| --- | --- |
| [Team member 1] | [Roll number 1] |
| [Team member 2] | [Roll number 2] |
| [Team member 3] | [Roll number 3] |
| [Team member 4] | [Roll number 4] |

## License

The project code uses the [MIT License](LICENSE). The Home Credit data and course PDFs remain subject to their respective terms.
