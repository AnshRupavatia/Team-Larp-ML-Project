@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%~dp0.venv\Scripts\python.exe".
    echo Run setup first:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo   .venv\Scripts\python.exe -m pip install -e ".[test]"
    pause
    exit /b 1
)

set "RUN_DIR=%~1"
if "%RUN_DIR%"=="" (
    if exist "models\audited\input_schema.json" (
        set "RUN_DIR=models\audited"
    ) else if exist "models\primary\input_schema.json" (
        set "RUN_DIR=models\primary"
    ) else (
        echo [ERROR] No trained model bundle found in models\audited or models\primary.
        echo Run the training and evaluation commands first:
        echo   .venv\Scripts\python.exe -m loan_default.audit_train
        echo   .venv\Scripts\python.exe -m loan_default.audit_evaluate
        pause
        exit /b 1
    )
)

echo Launching Loan Risk Benchmarks UI using "%RUN_DIR%"...
"%PYTHON_EXE%" scripts\run_app.py --run "%RUN_DIR%"
if errorlevel 1 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
    exit /b 1
)
endlocal
