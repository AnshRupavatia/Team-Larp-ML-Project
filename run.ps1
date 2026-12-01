$project = $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Set up the project virtual environment using README.md.'
}

Push-Location -LiteralPath $project
try {
    & $python -m app.launch --run 'models/audited'
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
