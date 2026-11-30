@echo off
setlocal
cd /d "%~dp0" || exit /b 1
rem StratFlow Windows commands; use Windows Anaconda Prompt with start_flow active.
rem Usage: stratflow.bat [help|conda-create|install|install-dev|deps-compile|deps-compile-dev|deps-sync|test|lint|ui|notebooks|package|demo|rl-train]
set "TASK=%~1"
if "%TASK%"=="" set "TASK=help"
if /I "%TASK%"=="help" goto help
if /I "%TASK%"=="conda-create" goto conda-create
if /I "%TASK%"=="install" if /I not "%CONDA_DEFAULT_ENV%"=="start_flow" goto bad-env
if /I "%TASK%"=="install-dev" if /I not "%CONDA_DEFAULT_ENV%"=="start_flow" goto bad-env
if /I "%TASK%"=="check-conda" if /I not "%CONDA_DEFAULT_ENV%"=="start_flow" goto bad-env
if /I "%TASK%"=="install" goto install
if /I "%TASK%"=="install-dev" goto install-dev
if /I "%TASK%"=="deps-compile" goto deps-compile
if /I "%TASK%"=="deps-compile-dev" goto deps-compile-dev
if /I "%TASK%"=="deps-sync" goto deps-sync
if /I "%TASK%"=="deps-sync-dev" goto deps-sync-dev
if /I "%TASK%"=="test" goto test
if /I "%TASK%"=="lint" goto lint
if /I "%TASK%"=="ui" goto ui
if /I "%TASK%"=="notebooks" goto notebooks
if /I "%TASK%"=="package" goto package
if /I "%TASK%"=="demo" goto demo
if /I "%TASK%"=="rl-train" goto rl-train
if /I "%TASK%"=="test-notebooks" goto test-notebooks
if /I "%TASK%"=="gap-notebooks" goto gap-notebooks
if /I "%TASK%"=="advanced-notebooks" goto advanced-notebooks
if /I "%TASK%"=="rag-anomaly-notebooks" goto rag-anomaly-notebooks
if /I "%TASK%"=="proxy-rag-notebook" goto proxy-rag-notebook
if /I "%TASK%"=="proxy-data" goto proxy-data
if /I "%TASK%"=="rag-anomaly-batch" goto rag-anomaly-batch
if /I "%TASK%"=="report-methodologies" goto report-methodologies
if /I "%TASK%"=="rl-notebooks" goto rl-notebooks
if /I "%TASK%"=="check-conda" goto check-conda
echo Unknown command: %TASK%
exit /b 2
:bad-env
echo ERROR: Activate start_flow first: conda activate start_flow
exit /b 2
:conda-create
call conda env create -f environment.yml
exit /b %errorlevel%
:install
python scripts/dependencies.py install
exit /b %errorlevel%
:install-dev
python scripts/dependencies.py install-dev
exit /b %errorlevel%
:deps-compile
python scripts/dependencies.py deps-compile
exit /b %errorlevel%
:deps-compile-dev
python scripts/dependencies.py deps-compile-dev
exit /b %errorlevel%
:deps-sync
python scripts/dependencies.py deps-sync
exit /b %errorlevel%
:deps-sync-dev
python scripts/dependencies.py deps-sync-dev
exit /b %errorlevel%
:test
python -m pytest -q
exit /b %errorlevel%
:lint
python -m ruff check src tests dashboard scripts
exit /b %errorlevel%
:ui
python -m streamlit run dashboard/app.py
exit /b %errorlevel%
:notebooks
python -m jupyter lab notebooks
exit /b %errorlevel%
:package
python scripts/package_project.py
exit /b %errorlevel%
:demo
python -m stratflow --detector vector --backend numpy
exit /b %errorlevel%
:rl-train
stratflow_rl --detector statistical --episodes 80
exit /b %errorlevel%

:check-conda
exit /b 0
:test-notebooks
set "STRATFLOW_RUN_NOTEBOOKS=1"
python -m pytest tests/test_notebooks.py tests/test_anomaly_rag_notebooks.py tests/test_proxy_notebook.py -q
exit /b %errorlevel%
:gap-notebooks
python scripts/build_gap_notebooks.py
exit /b %errorlevel%
:advanced-notebooks
python scripts/build_advanced_notebooks.py
exit /b %errorlevel%
:rag-anomaly-notebooks
python scripts/build_rag_anomaly_notebooks.py
exit /b %errorlevel%
:proxy-rag-notebook
python scripts/build_proxy_rag_notebook.py
exit /b %errorlevel%
:proxy-data
python scripts/generate_proxy_sample_data.py
exit /b %errorlevel%
:rag-anomaly-batch
python -m stratflow.anomaly_rag.batch --jobs config/anomaly_batch_example.yaml
exit /b %errorlevel%
:report-methodologies
python scripts/build_methodology_report.py --format both --execute
exit /b %errorlevel%
:rl-notebooks
python scripts/build_rl_notebooks.py
exit /b %errorlevel%
:help
echo StratFlow Windows commands:
echo   conda-create install install-dev deps-compile deps-compile-dev deps-sync deps-sync-dev
echo   test test-notebooks lint ui notebooks package demo rl-train
echo   gap-notebooks advanced-notebooks rag-anomaly-notebooks proxy-rag-notebook
echo   proxy-data rag-anomaly-batch report-methodologies rl-notebooks check-conda
exit /b 0
