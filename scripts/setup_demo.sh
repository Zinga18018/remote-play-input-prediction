#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Creating virtual environment..."
python -m venv .venv

echo "[2/4] Activating virtual environment..."
source .venv/bin/activate

echo "[3/4] Upgrading pip and installing dependencies..."
python -m pip install --upgrade pip
pip install -e ".[dev]"

echo "[4/4] Running the local smoke demo..."
remoteplay simulate recordings/toy --sessions 6 --seconds 10
remoteplay train recordings/toy runs/vit --model vit --epochs 5
python -m pytest -q

echo "Done. The local demo has finished."
