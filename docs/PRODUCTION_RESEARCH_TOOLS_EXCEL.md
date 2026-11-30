# StratFlow v0.18.0 — Unified Production & Research workspace

## Navigation

Config `config/base.yaml` now enables the **Tools** tab alongside Time-Series
Construction, Research & Experimentation, Model Evaluation and Anomaly Detection.
The former `Tools and diagnostics` remains as an alias for existing configurations.
`llm_config/` remains the single editable source for agent definitions/prompts;
`config/` contains system profiles, application settings, sidebar/UI and Tools options.

## JupyterLab

Install `python -m pip install -e '.[notebooks]'`. You can always use
`conda activate start_flow && jupyter lab --ip=127.0.0.1` from your terminal.
To start/stop **from Streamlit**, explicitly set:

```yaml
tools:
  jupyter_launch_enabled: true
  jupyter_root: ""  # defaults to project/notebooks or ~/stratflow/notebooks
  jupyter_port: 0  # automatic local port
```

Then run Streamlit **only on a trusted machine and only on localhost**:

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open Tools, acknowledge the local trust warning and press **Start JupyterLab**.
The server starts via `sys.executable -m jupyterlab`, binds `127.0.0.1`,
uses a per-launch random authentication token, runs in the configured notebook
root and writes private logs under `~/stratflow/logs/jupyterlab.log`.
Press **Stop JupyterLab** to terminate only the process launched by StratFlow.
No shell commands or remote IPs can be supplied through the UI. The tokenized
URL is for localhost and may be inaccessible from a cloud-hosted dashboard.

**Security:** Jupyter executes arbitrary Python with the dashboard's filesystem
and environment access. The UI is not an authentication boundary. The manager
is intentionally disabled by default to prevent remote users from launching
Python on a shared host. Use your workstation or a separately authenticated
JupyterHub for multi-user deployment.

## Python Excel integration

The new code is split into:

```
excel/
  README.md                  Workbook setup and feature map
  StratFlow_Excel_Starter.xlsx
  vba/StratFlowMacros.bas     Tiny RunPython launchers (no financial logic)
src/stratflow/excel/
  facade.py                  Shared production/research service API
  addin.py                   Worksheet I/O only
  cli.py                     Capabilities, offline demo, setup instructions
```

The open-source xlwings library connects local desktop Excel to the Python
package; the standard xlwings add-in supplies `RunPython`.

- Construction: multiple vendor selection, anomaly ranking, human source
  approval, proxy file attachment, gap-fill proposal, final human review, run
  history. All state and review actions persist to existing SQLite tables.
- Research: compare methods and resample market data.
- Evaluation: common-mask gap-fill backtests (plus Python API drift/detector metrics).
- Anomaly: numerical/RAG detection through the existing anomaly factory.
- Market data: configured local/Yahoo provider factory.
- Agents: every configured specialist agent or workflow through the common
  `AgentWorkflowService` interface and approved tool registry.

This is **not** a compiled Excel native add-in or an Office web extension.
The starter workbook is `.xlsx` without macros. Convert it to `.xlsm`, import
`StratFlowMacros.bas`, and install xlwings to activate the Python commands.
For source VBA configuration, see [Excel README](../excel/README.md).

## Testing

Run `python -m pytest tests/test_tools_excel_integration.py -q` and
`stratflow_excel demo`; offline tests do not require Excel, LiteLLM credentials
or JupyterLab installed. End-to-end desktop Excel and live notebook server
operation require real user environments.

Current limitations: Excel does not inherit an unpersisted Streamlit sidebar
model choice. Set an Excel provider/model override or use common environment
settings. API tokens never belong in a workbook. Large price arrays stay inside
Python/SQLite and never appear in a text model request.
