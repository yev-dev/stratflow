"""Idempotent startup for the local StratFlow persistence workspace.

Not a Streamlit dependency: CLIs, Excel and notebooks can use the same service.
Opening the SQLite store applies the existing table schema on first launch.
"""
from __future__ import annotations

from pathlib import Path

from stratflow.config import AppConfig
from stratflow.db.sqlite_store import SQLiteDBStore
from stratflow.utils.paths import initialize_home


def bootstrap_workspace(settings: AppConfig) -> Path:
    """Prepare ~/stratflow and main SQLite database, preserving prior contents."""
    root = initialize_home().home
    with SQLiteDBStore(settings.database.sqlite_path):
        pass
    return root
