$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

if (-not (Test-Path "requirements.txt")) {
    Write-Error "requirements.txt not found in $root"
    exit 1
}

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

& ".\.venv\Scripts\Activate.ps1"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Set-Location "$root\src"
python cli.py init
Set-Location $root

if (Test-Path "models\classifier.joblib") {
    Write-Host "Model already trained, skipping training."
} else {
    python src/cli.py train --dataset data/raw/phishing_email.csv --model logistic
}

Write-Host "Setup complete."