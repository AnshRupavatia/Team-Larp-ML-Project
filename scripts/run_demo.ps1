[CmdletBinding()]
param(
    [string]$RunDir,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot

if (-not $RunDir) {
    $RunDir = Join-Path $projectDir 'models/primary'
}
if (-not (Test-Path -LiteralPath $RunDir -PathType Container)) {
    throw "Run folder '$RunDir' was not found. Get the frozen Home Credit run folder from the team and pass its path with -RunDir."
}
$runPath = (Resolve-Path -LiteralPath $RunDir).ProviderPath

$requiredFiles = @(
    'input_schema.json'
    'run_metadata.json'
    'test/metrics.csv'
    'models/pca_logistic.joblib'
    'models/decision_tree.joblib'
    'models/random_forest.joblib'
    'models/adaboost.joblib'
    'models/gradient_boosting.joblib'
    'models/xgboost.joblib'
    'models/logistic_reference.joblib'
)
$missing = foreach ($file in $requiredFiles) {
    $item = Get-Item -LiteralPath (Join-Path $runPath $file) -ErrorAction SilentlyContinue
    if (-not $item -or $item.PSIsContainer -or $item.Length -eq 0) {
        "  $file"
    }
}
if ($missing) {
    $message = @("The demo run at '$runPath' is missing these files or they are empty:") + $missing
    $message += 'Get them from the same frozen run and place them at the paths shown.'
    throw ($message -join [Environment]::NewLine)
}

if (-not $Python) {
    $Python = Join-Path $projectDir '.venv/Scripts/python.exe'
}
$pythonCommand = Get-Command -Name $Python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $pythonCommand) {
    throw "Python executable '$Python' was not found. Follow the README environment setup or pass a Python executable with -Python."
}

$previousArtifacts = $env:LOAN_ARTIFACTS
$appPath = Join-Path $projectDir 'app/app.py'
Push-Location -LiteralPath $projectDir
try {
    $env:LOAN_ARTIFACTS = $runPath
    & $pythonCommand.Source -m streamlit run $appPath
    $streamlitExitCode = $LASTEXITCODE
}
finally {
    $env:LOAN_ARTIFACTS = $previousArtifacts
    Pop-Location
}
exit $streamlitExitCode
