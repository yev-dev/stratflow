"""JupyterLab lifecycle and environment/file diagnostics (presentation only)."""

import os
import sys
from importlib import metadata, util
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import plotly.express as px
import pandas as pd
import streamlit as st

from stratflow.db.factory import create_db_store
from stratflow.tools.file_compare import compare_files
from stratflow.services.jupyter_lab import get_jupyter_manager, resolve_jupyter_root

DEPENDENCIES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "qdrant-client": "qdrant_client",
    "langgraph": "langgraph",
    "litellm": "litellm",
    "streamlit": "streamlit",
    "seaborn": "seaborn",
    "matplotlib": "matplotlib",
    "PyYAML": "yaml",
    "pypdf": "pypdf",
    "plotly": "plotly",
    "python-docx": "docx",
    "yfinance (optional market data)": "yfinance",
    "python-dotenv": "dotenv",
    "reportlab": "reportlab",
    "markdown-it-py": "markdown_it",
    "SciPy": "scipy",
    "pytest": "pytest",
    "nbformat": "nbformat",
    "nbclient": "nbclient",
    "ipykernel": "ipykernel",
    "jupyterlab": "jupyterlab",
    "xlwings (optional Excel integration)": "xlwings",
    "ruff": "ruff",
}


def dependency_report() -> list[dict[str, str]]:
    rows = []
    for package, module in DEPENDENCIES.items():
        found = util.find_spec(module) is not None
        try:
            version = metadata.version(package) if found else "missing"
        except metadata.PackageNotFoundError:
            version = "installed (version unknown)" if found else "missing"
        rows.append({"Dependency": package, "Status": "OK" if found else "Missing",
                     "Version": version})
    return rows


def render(context) -> None:
    from stratflow.clients.context import LLMContext

    config = LLMContext.config_from(context)

    st.subheader("Tools")
    st.caption("Developer tools for the unified StratFlow Production & Research workspace.")

    with st.container(border=True):
        st.markdown("#### JupyterLab research workspace")
        st.caption("Open notebooks in the same Python environment as StratFlow. "
                   "Jupyter executes arbitrary code: only enable this on a trusted, "
                   "locally hosted dashboard. The notebook server binds to 127.0.0.1 only.")
        manager = get_jupyter_manager()
        state = manager.status()
        root = resolve_jupyter_root(config.tools.jupyter_root)
        st.code(f"Python: {sys.executable}\nNotebooks: {root}", language="text")
        if state.running:
            st.success(f"JupyterLab running (PID {state.pid})")
            st.link_button("Open local JupyterLab", state.url)
            if st.button("Stop JupyterLab", key="tools_jupyter_stop"):
                manager.stop()
                st.rerun()
        else:
            if not config.tools.jupyter_launch_enabled:
                st.info("Local Jupyter launch is disabled by default for security. "
                        "Set tools.jupyter_launch_enabled: true in config/base.yaml "
                        "and run Streamlit on 127.0.0.1 to enable Start.")
            confirmed = st.checkbox("I am using a trusted local computer and understand "
                                    "that Jupyter notebooks execute Python code",
                                    key="tools_jupyter_confirm")
            if st.button("Start JupyterLab", key="tools_jupyter_start",
                         disabled=not (confirmed and config.tools.jupyter_launch_enabled)):
                try:
                    manager.start(root, enabled=config.tools.jupyter_launch_enabled,
                                  port=config.tools.jupyter_port)
                    st.rerun()
                except (RuntimeError, OSError, PermissionError, ValueError) as exc:
                    st.error(f"JupyterLab could not start: {exc}")
        st.caption("You can also launch notebooks in a terminal: "
                   "`conda activate start_flow && jupyter lab --ip=127.0.0.1 --no-browser`. "
                   "Install the optional notebooks dependencies if missing.")

    with st.expander("Excel integration setup (xlwings)", expanded=False):
        st.write("The open-source Python bridge is in src/stratflow/excel/. "
                 "The Excel macro module, starter workbook, and instructions are in excel/.")
        st.code("python -m pip install -e '.[excel]'\nxlwings addin install\nstratflow_excel --help",language="bash")
        st.caption("Desktop Excel on Windows or macOS is required for xlwings. "
                   "The Streamlit service does not start Excel automatically.")

    st.divider()
    st.subheader("Environment diagnostics")
    st.caption("Inspect installed Python dependencies, local services and file differences.")

    with st.expander("Active environment", expanded=True):
        if st.button("Validate environment"):
            st.write(f"Python executable: `{sys.executable}`")
            st.write(f"Python version: `{sys.version.split()[0]}`")
            st.write(f"Active Conda environment: `{os.getenv('CONDA_DEFAULT_ENV', 'not active')}`")
            st.caption("Developer and notebook dependencies are optional for the main dashboard.")
            rows = dependency_report()
            st.dataframe(pd.DataFrame(rows), width="stretch")
            try:
                with urlopen(
                    f"{(config.llm.api_base or 'http://localhost:11434').rstrip('/')}/api/tags",
                    timeout=3,
                ) as response:
                    st.success(f"Ollama: HTTP {response.status}")
            except (URLError, OSError, TimeoutError) as exc:
                st.warning(f"Ollama is unavailable: {type(exc).__name__}")
            sqlite_path = Path(config.database.sqlite_path)
            st.write(f"Configured database: {sqlite_path}")
            st.write(f"Database exists: {sqlite_path.is_file()}")

    st.divider()
    st.subheader("Compare two files")
    st.caption("CSV is compared row-by-row in its original order. JSON keys are normalized; "
               "PDFs are compared using extracted text, not visual layout.")
    left_col, right_col = st.columns(2)
    with left_col:
        left = st.file_uploader("Original file", type=["csv", "json", "txt", "md", "log", "pdf"],
                                key="compare_left")
    with right_col:
        right = st.file_uploader("Updated file", type=["csv", "json", "txt", "md", "log", "pdf"],
                                 key="compare_right")

    if st.button("Compare files", disabled=left is None or right is None):
        try:
            if left.size > 15_000_000 or right.size > 15_000_000:
                raise ValueError("Files larger than 15 MB are not supported in this UI")
            report = compare_files(left.name, left.getvalue(), right.name, right.getvalue())
            st.session_state["file_compare_report"] = report
        except (ValueError, OSError, UnicodeError) as exc:
            st.error(f"File comparison failed: {exc}")

    report = st.session_state.get("file_compare_report")
    if report:
        st.success("Files are identical" if report.identical else "Differences found")
        st.json(report.summary)
        st.code(report.unified_diff or "(no differences)", language="diff")
        st.download_button(
            "Download difference report", report.to_markdown().encode("utf-8"),
            "file_comparison_report.md", mime="text/markdown",
        )

    with st.expander("Stored time series and audit log"):
        try:
            with create_db_store(config.database) as store:
                available = store.list_series()
                if not available:
                    st.info("No series stored yet. Use the anomaly or time-series tab to save one.")
                else:
                    st.dataframe(pd.DataFrame(available), width="stretch")
                    chosen = st.selectbox(
                        "Inspect series", [row["series_id"] for row in available],
                        key="stored_series_inspection",
                    )
                    data = store.select_series(chosen)
                    st.plotly_chart(px.line(data), key="stored_series_chart")
                    st.dataframe(pd.DataFrame(store.get_operations(chosen)),
                                 width="stretch")
        except (ValueError, OSError) as exc:
            st.error(f"Cannot read storage: {exc}")
