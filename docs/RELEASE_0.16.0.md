# StratFlow v0.16.0 release notes

This release maintains the three-mode Time-Series Construction workflow and makes
**LangGraph the required runtime workflow engine**, including deterministic
source screening, recommendations, source approvals, proxy attachment, gap
proposals and final approval. No manual numerical action bypasses the
LangGraph entry points in the dashboard or construction CLI.

## Changes

- System settings and dashboard navigation in `config/*.yaml`; specialist agent,
  prompt, general template and anomaly instruction catalogues in
  `llm_config/*.yaml`, with no duplicate editable copies.
- New `ConstructionGraphEngine` orchestrates all three modes, using a small
  checkpoint contract and the existing SQLite-backed business services.
- Both human gates remain mandatory; raw price arrays and model secrets are
  excluded from graph state and model context.
- Dashboard default tab and enabled tabs are controlled by YAML. Only the
  selected page is rendered; a single sidebar controls the effective LiteLLM
  provider/model/client for the active page.
- Collapsible sidebar LLM connection test uses a bounded prompt with an empty
  context; model failures are shown directly without reading financial data.
- New read-only agent tools inspect construction run quality and permitted
  actions. `stratflow_agents --list-tools` and `--validate-config` support
  development and deployment verification.
- Examples and architecture explanation in
  [CONFIG_LANGGRAPH_AND_LLM_TOOLS.md](CONFIG_LANGGRAPH_AND_LLM_TOOLS.md).
- Fixed document prompt library to ignore the nested construction playbook
  section; packaged wheel now bundles both authoritative YAML directories.

## Installation

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e ".[dev,notebooks,reporting,market_data,rl]"
stratflow_agents --validate-config
python -m streamlit run dashboard/app.py
```

## Test results and limitation

A targeted offline regression selection returned **48 passed, 10 skipped**.
The offline graph test double exercised source screening, advice, source
approval, gap construction, final approval, SQLite persistence and bounded LLM
requests. The project wheel builds successfully and loads both YAML catalogues
outside the source checkout. **Real LangGraph execution, provider inference and
Streamlit rendering were not exercised here** because those dependencies are
not installed in this build runtime; integration tests should run after the
specified Python 3.11 installation. This is a research prototype, not a
production-validated financial data control.
