Write-Host "[1/4] Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv

Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Cyan
.\.venv\Scripts\Activate.ps1

Write-Host "[3/4] Upgrading pip and installing dependencies..." -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install -e ".[dev]"

Write-Host "[4/4] Running the local smoke demo..." -ForegroundColor Cyan
remoteplay simulate recordings/toy --sessions 6 --seconds 10
remoteplay train recordings/toy runs/vit --model vit --epochs 5
python -m pytest -q

Write-Host "Done. The local demo has finished." -ForegroundColor Green
