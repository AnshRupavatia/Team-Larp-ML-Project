PYTHON ?= python
ifeq ($(OS),Windows_NT)
VENV_PYTHON ?= .venv/Scripts/python.exe
else
VENV_PYTHON ?= .venv/bin/python
endif

DATA ?= data/raw/application_train.csv
PROFILE ?= home_credit
SPLITS ?= data/processed/primary
RUN ?= models/reproduced
UI_RUN ?= models/audited

.PHONY: setup reproduce data train evaluate app report test

setup:
	$(PYTHON) -m venv .venv
	"$(VENV_PYTHON)" -m pip install -r requirements.txt
	"$(VENV_PYTHON)" -m pip install -e ".[test]"

data:
	"$(VENV_PYTHON)" -m loan_default.data "$(DATA)" --profile "$(PROFILE)" --output-dir "$(SPLITS)" --features-out "$(SPLITS)/feature_decisions.csv"
	"$(VENV_PYTHON)" -m loan_default.analysis.eda "$(SPLITS)/train_borrowers.csv"

train:
	"$(VENV_PYTHON)" -m loan_default.train --splits-dir "$(SPLITS)" --output-dir "$(RUN)" --threads 2

evaluate:
	"$(VENV_PYTHON)" scripts/run_evaluation.py --profile "$(PROFILE)" --splits "$(SPLITS)" --run "$(RUN)"

app:
	"$(VENV_PYTHON)" -m app.launch --run "$(UI_RUN)"

reproduce:
	"$(VENV_PYTHON)" -m loan_default.audit_train --raw "$(DATA)"
	"$(VENV_PYTHON)" -m loan_default.audit_evaluate --output artifacts/reproduced-results

report:
	@echo "Final benchmark report: docs/report/REPORT.pdf"
	@echo "Head of Risk memo: docs/report/HEAD_OF_RISK.md"

test:
	"$(VENV_PYTHON)" -m pytest -q
