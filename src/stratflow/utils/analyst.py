"""Identify the local workstation analyst without storing a home path."""
import getpass
from pathlib import Path


def current_analyst() -> str:
    try:
        name = Path.home().name.strip()
    except (OSError, RuntimeError):
        name = ""
    return name or getpass.getuser()
