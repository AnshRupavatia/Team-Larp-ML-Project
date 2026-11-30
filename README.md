# Topic 5 — Predicting Loan Defaults

Team Larp benchmarks supervised models on Home Credit loan applications and serves the fitted pipelines through Streamlit.

## Problem statement

Rank applications by the risk of payment difficulty while using only the selected application features. Compare the prescribed classifiers and PCA benchmark on the same split, then examine visualization, efficiency, and errors. Read the [topic brief](docs/rubric/Topic5_Loan_Default_Prediction.pdf) and [marking scheme](docs/rubric/ML_project.pdf).

## Dataset

Use Home Credit's `application_train.csv` under the competition terms. Put the unmodified file in `data/raw/`. See the [data guide](data/README_DATA.md) for the source, download instructions, checksum, sample size, feature exclusions, and split counts.

## Project structure

```text
app/                         Streamlit entry point and assets
archive/                     Historical plans and local archived outputs
data/                        Source guide, raw data, and generated splits
docs/                        Rubric, viva guide, runbook, and report placeholders
models/                      Local fitted pipelines and model inventory
notebooks/                   Reserved for notebooks; current workflow uses CLIs
results/                     Preserved analysis, plots, tables, and metrics
scripts/                     PowerShell launcher and thin Python wrappers
src/loan_default/            Installable benchmark package
tests/                       Existing suite, synthetic fixture, and layout checks
```

[Complete inventory and move plan](RESTRUCTURE_PLAN.md)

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

## How to reproduce

Run `make setup`, then `make data`, `make train`, and `make evaluate` in that order. The [runbook](docs/REPRODUCTION.md) gives the equivalent commands without Make and the synthetic smoke workflow. There were no notebooks in the original repository. The current workflow uses the Python CLIs.

## Run the UI

Put the frozen run under `models/primary/` as described in the [models guide](models/README.md), then run from the repository root:

```powershell
.venv/Scripts/python.exe -m streamlit run app/app.py
```

Use the local URL printed by Streamlit. The [PowerShell launcher](scripts/run_demo.ps1) checks the run files first. To choose a different run, pass `-RunDir` to it or set `LOAN_ARTIFACTS` before starting Streamlit. Use the [demo walkthrough](docs/demo_viva.md) to rehearse.

## Results summary

Reserved for the final report pass. The existing [benchmark and analysis](results/results.md), [test metrics](results/metrics/test_metrics.csv), and [cost memo](results/risk_memo.md) are preserved.

## Team members

| Member | Roll number |
| --- | --- |
| Utkarsh Rastogi | NEEDS_INPUT |
| Vraj Vashi | NEEDS_INPUT |
| Ansh Rupavatia | NEEDS_INPUT |
| Kabir Ahuja | NEEDS_INPUT |

## License

The project code uses the [MIT License](LICENSE). The Home Credit data and course PDFs remain subject to their respective terms.
