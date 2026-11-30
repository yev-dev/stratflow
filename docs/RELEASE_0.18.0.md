# StratFlow 0.18.0 — JupyterLab + Python Excel integration

**Application:** StratFlow | **Conda environment:** `start_flow` | **Python:** 3.11

## New Tools tab

- Included as the fifth default dashboard workspace, configured in `config/base.yaml`.
- Local JupyterLab start/stop and open-link control. Starts through the same
  Python interpreter as StratFlow, binds to `127.0.0.1`, issues a fresh session
  token, restricts logs to the local user and does not use `shell=True`.
- **Disabled by default**: enable `tools.jupyter_launch_enabled: true` only on
  a trusted, local-only Streamlit installation. The UI also requires a checkbox.
- Keeps existing environment health checks, stored-series inspector and file diff.

## Python Excel bridge

- Open-source `xlwings` optional extra; supports desktop Excel Windows/macOS.
- Source tree now contains `excel/` setup kit with `.xlsx` starter workbook,
  VBA `RunPython` module and Excel-specific README.
- Python sources live in `src/stratflow/excel/`: typed service facade,
  presentation-only Excel adapter, and Excel CLI.
- Excel operations call existing anomaly, gap-filling, resampling, model
  evaluation, market-data, agent and LangGraph construction services.
- Both human construction approval gates remain explicit and persisted in SQLite.
- `stratflow_excel capabilities`, `demo`, `setup`, `export-template --output <dir>`.
- The `.xlsx` has no embedded macro; save a trusted copy as `.xlsm` in Excel,
  import the included `.bas` module, and install the standard xlwings add-in.
  This is not a precompiled native `.xlam` / Office web extension.

## Structure

```
stratflow/
  dashboard/app.py
  dashboard/tabs/tools.py
  config/base.yaml
  llm_config/
  src/stratflow/services/jupyter_lab.py
  src/stratflow/excel/{facade,addin,cli}.py
  excel/{README.md,StratFlow_Excel_Starter.xlsx,vba/StratFlowMacros.bas}
  tests/test_tools_excel_integration.py
  docs/PRODUCTION_RESEARCH_TOOLS_EXCEL.md
```

## Offline verification

- Focused regression: 43 passed, 7 skipped (no Streamlit or live LangGraph here).
- Source code compileall and standalone Python Excel CLI demo passed.
- Wheel build succeeded using setuptools; wheel package imports and worksheet
  kit export were verified outside the source tree.
- Jupyter process start/stop and security arguments tested with a process double.
- Real desktop Excel, live JupyterLab and live LiteLLM need installed
  dependency-specific integration testing by the operator.
- Full regression-suite collection is blocked by unavailable LangGraph; this
  result is not represented as a successful full-suite run.

## Sources

- https://docs.xlwings.org/en/latest/installation.html
- https://docs.xlwings.org/en/latest/addin.html
- https://docs.xlwings.org/en/stable/vba.html
- https://jupyter-server.readthedocs.io/en/latest/other/full-config.html
