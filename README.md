# Topic 5 — Predicting Loan Defaults

Team Larp benchmarks nine supervised pipelines on 120,000 Home Credit loan applications and serves the fitted pipelines through Streamlit.

[Final report (PDF)](docs/report/REPORT.pdf) · [Rubric evidence](COMPLIANCE_MATRIX.md) · [Run the app](#run-the-ui)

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
results/audited/             Final aggregate evidence, figures and UI screenshots
results/                     Earlier seven-model course evidence
scripts/                     App launch, browser QA and report export
src/loan_default/            Installable benchmark package
tests/                       Existing suite, synthetic fixture, and layout checks
```

## Setup

Use Python 3.12. From the repository root:

```powershell
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install -e ".[test]"
& $py -m pytest -q
```

On Linux or macOS, use `.venv/bin/python` and the corresponding shell syntax. The installed package is imported as `loan_default`.

## Reproduce the final run

From the repository root and with the real CSV in place, run these in order. Training creates the stratified splits, tunes the models on training folds and builds the frozen bundle. Evaluation freezes the ranking choice, policies and calibration on validation before scoring the holdout.

```powershell
& $py -m loan_default.audit_train
& $py -m loan_default.audit_evaluate
```

The existing Make targets and [legacy runbook](docs/REPRODUCTION.md) reproduce the earlier seven-model benchmark. The installable source implements both paths.

## Run the UI

After training and evaluating the audited bundle, start RiskLens from the repository root. The launcher loads the project’s light Streamlit theme.

```powershell
& $py -m app.launch --run models/audited
```

Open the local URL printed by Streamlit. Choose **Risk assessment** to score the example or enter an application, and use the sidebar to switch models or thresholds. Open **Why this prediction?** for a local explanation or compare all nine scores. **Batch scoring** provides the input template, upload, and results download. **Model performance**, **Cost-sensitive policy**, and **Explainability** show the benchmark evidence and simulated policy results.

Use **Data & PCA** for training distributions, correlations, and a scree plot. **Model performance → Efficiency** compares the published resource measurements and displays the Pareto frontier. **Error analysis** shows all-model and subgroup errors at the frozen review cutoffs, the benchmark cutoff, or the sidebar cutoff when local holdout predictions and subgroup assignments are available.

The [UI changelog](app/UI_CHANGELOG.md) includes the browser check and screenshot command for RiskLens. The published report screenshots show the original interface.

## Results summary

Logistic regression was selected by validation ROC AUC (0.6683). LightGBM led held-out ROC AUC (0.6807) and average precision (0.1642) against an 0.0807 adverse rate. A shared 0.50 cutoff caught zero adverse cases. The logistic cutoff of 0.0961, frozen on validation under the 10:1 cost assumption, caught 779 of 1,453 adverse test cases and reduced simulated cost from 807.22 to 627.67 units per thousand applications. [Final metrics](results/audited/tables/test_metrics.csv) · [Policy evidence](results/audited/tables/policies.csv)

## Report and verification

- [PDF](docs/report/REPORT.pdf) · [Word](docs/report/REPORT.docx) · [Markdown](docs/report/REPORT.md)
- [Rubric evidence](COMPLIANCE_MATRIX.md) · [Risk memo](docs/report/HEAD_OF_RISK.md)

To refresh the screenshots and report exports, install the optional report tools into your active environment. Use the installed Chrome path shown below or install Playwright Chromium and omit `--browser`.

```powershell
& $py -m pip install -r requirements-report.txt
$browser = 'C:/Program Files/Google/Chrome/Application/chrome.exe'
& $py -m scripts.check_audited_ui --browser $browser
& $py -m scripts.export_report docs/report/REPORT.md --browser $browser
```

## Team members

| Member | Contributions documented in Git |
| --- | --- |
| Utkarsh Rastogi | Cohort preparation, source audit, preprocessing and EDA |
| Vraj Vashi | Benchmark pipelines, training CLI, frozen scoring and PCA evidence |
| Ansh Rupavatia | Benchmark evaluation, cost policy, UI integration and final audit |
| Kabir Ahuja | Streamlit demo launcher and timing-sensitive feature review |

See the [report contribution table](docs/report/REPORT.md#appendix-b--rubric-mapping-and-reproduction) for commit references.

## License

The project code uses the [MIT License](LICENSE). The Home Credit data and course PDFs remain subject to their respective terms.
