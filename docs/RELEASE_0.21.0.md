# StratFlow v0.21.0 — Horizontal tabs, session-safe LLM settings and portable dependencies

## Workspace navigation

- Use native horizontal `st.tabs` (Streamlit >=1.55) with active-tab state and `on_change="rerun"`. Only the active workspace's service code executes. No sidebar page radio.
- Configure tab names and default selection in `config/base.yaml`, `dashboard.enabled_tabs` and `dashboard.default_tab`. `Document Intelligence` and `Tools` remain part of the main application.
- The common sidebar is reserved for selecting LLM provider/model/client mode, masked session credentials, and the optional sanity-check prompt.

## Provider selection and credentials

- Source of secrets is `~/stratflow/.env` (or OS process environment). `STRATFLOW_HOME` may override the root. Supported env keys include `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_TOKEN` and `GITHUB_TOKEN`; Ollama typically needs no token. Azure and custom gateways use their own environment keys.
- UI provider selection populates a model dropdown from configured model profiles and the local LiteLLM model catalogue; an exact-model-ID option handles enterprise deployments and newly released models. Local Ollama models can optionally be discovered from its API. Catalogue visibility does **not** guarantee provider access.
- The masked token field overrides the environment for that browser session only. It is never written into SQLite/YAML. The same active model/client configuration is passed to all workspaces, including Document Intelligence and the sanity-check action.
- **Refresh LLM session / clear overrides** removes selected models, credentials and sanity-check result from Streamlit session state. It does not revoke provider keys, delete your `.env`, or clear process environment values. To change a `.env` key, edit the file and restart the application.
- Client modes remain `standard`, `batched`, `budgeted`; all use LiteLLM.

## Persistent application root

By default every relative SQLite database, Qdrant path, report, document, RL policy and log path resolves beneath `~/stratflow/`. The dashboard creates the root and standard subfolders on startup. For isolated development, use `STRATFLOW_HOME`. The JupyterLab launcher also writes logs to the same root.

```
~/stratflow/
  .env                  # user-supplied credentials; never commit
  data/
    stratflow.sqlite3   # main workflow, audit and series DB
    insights.sqlite3    # document index
    qdrant_documents/
  reports/
  logs/
  uploads/
  documents/
  notebooks/            # on-demand notebook workspace
```

Run `stratflow --init-home` to initialise the editable `.env` template as well.

## Cross-platform dependency management

The **single runtime dependency declaration** is `requirements.in`, which is read into the installed wheel metadata using setuptools dynamic dependencies. `requirements.txt` is an installable cross-platform bootstrap. For production repeatability, use **Python 3.11 in each target OS** to create platform-specific resolved locks:

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install 'pip-tools>=7'
python -m piptools compile --resolver=backtracking -o requirements.txt requirements.in
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

On Windows, `stratflow.bat deps-compile` / `stratflow.bat install` provide the same operations as `make deps-compile` / `make install` on Unix. For development, compile `requirements-dev.in` to `requirements-dev.txt` on the target machine and install it. Locked Linux transitive builds should **not** be assumed compatible with Windows; resolve and test on each platform. See `docs/CONDA_SETUP.md`.

**Build limitation:** A full pinned `requirements.txt` could not be generated in the release runtime because package-registry access and a Python 3.11 resolver are unavailable. This release therefore supplies the portable bootstrap plus reproducible on-machine `pip-compile` commands, not a falsely labelled lockfile.

## Boundaries

- The app has not been live-tested in Streamlit here; source imports, wheels, config, model selection and SQLite have offline tests.
- `.env` credentials remain process-global. For multi-user hosting, place inference in isolated, credential-scoped workers rather than reusing one process across users.
