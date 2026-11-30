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
DEMO_RUN ?= models/primary

.PHONY: setup data train evaluate app report test clean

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
	"$(VENV_PYTHON)" scripts/run_app.py --run "$(DEMO_RUN)"

report:
	@echo "Final benchmark report: docs/report/REPORT.pdf"
	@echo "Head of Risk memo: docs/report/HEAD_OF_RISK.md"

test:
	"$(VENV_PYTHON)" -m pytest -q

clean:
	"$(VENV_PYTHON)" scripts/archive_generated.py
