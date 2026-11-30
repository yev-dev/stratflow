#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda is required. Install Miniforge, Miniconda, or Anaconda first." >&2
  exit 1
fi

if [[ -n "${STRATFLOW_CONDA_ENV:-}" ]]; then
  CONDA_ENV="$STRATFLOW_CONDA_ENV"
elif conda env list | awk '{print $1}' | grep -Fxq strat_flow; then
  CONDA_ENV="strat_flow"
elif conda env list | awk '{print $1}' | grep -Fxq start_flow; then
  CONDA_ENV="start_flow"
else
  echo "No StratFlow Conda environment found." >&2
  echo "Run: conda env create -f environment.yml" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

ADDRESS="${STRATFLOW_DASHBOARD_ADDRESS:-0.0.0.0}"
PORT="${STRATFLOW_DASHBOARD_PORT:-8501}"

echo "Starting StratFlow from: $PROJECT_ROOT"
echo "Conda environment: $CONDA_ENV"
echo "Network URL: http://$(hostname):$PORT"
echo "Local URL: http://127.0.0.1:$PORT"
echo "Press Ctrl+C to stop."

exec python -m streamlit run dashboard/app.py \
  --server.headless=true \
  --server.address="$ADDRESS" \
  --server.port="$PORT"
