@echo off
setlocal EnableExtensions

cd /d "%~dp0.."

where conda >nul 2>nul
if errorlevel 1 (
  echo Conda is required. Install Miniforge, Miniconda, or Anaconda first. 1>&2
  exit /b 1
)

if defined STRATFLOW_CONDA_ENV (
  set "CONDA_ENV=%STRATFLOW_CONDA_ENV%"
) else (
  call conda env list | findstr /b /c:"strat_flow " >nul 2>nul
  if not errorlevel 1 (
    set "CONDA_ENV=strat_flow"
  ) else (
    call conda env list | findstr /b /c:"start_flow " >nul 2>nul
    if not errorlevel 1 (
      set "CONDA_ENV=start_flow"
    ) else (
      echo No StratFlow Conda environment found. 1>&2
      echo Run: conda env create -f environment.yml 1>&2
      exit /b 1
    )
  )
)

call conda activate "%CONDA_ENV%"
if errorlevel 1 exit /b 1

if not defined STRATFLOW_DASHBOARD_ADDRESS set "STRATFLOW_DASHBOARD_ADDRESS=0.0.0.0"
if not defined STRATFLOW_DASHBOARD_PORT set "STRATFLOW_DASHBOARD_PORT=8501"

echo Starting StratFlow from: %CD%
echo Conda environment: %CONDA_ENV%
echo Local URL: http://127.0.0.1:%STRATFLOW_DASHBOARD_PORT%
echo Network URL: http://YOUR-COMPUTER-IP:%STRATFLOW_DASHBOARD_PORT%
echo Press Ctrl+C to stop.

python -m streamlit run dashboard/app.py --server.headless=true --server.address=%STRATFLOW_DASHBOARD_ADDRESS% --server.port=%STRATFLOW_DASHBOARD_PORT%
exit /b %ERRORLEVEL%
