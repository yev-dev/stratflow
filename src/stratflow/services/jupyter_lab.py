"""Local-only, opt-in JupyterLab subprocess lifecycle for the Tools workspace.

Business logic stays outside Streamlit. A single app-process manager owns only the
child it launched. No shell, no user-defined command and no remote network binding.
Jupyter executes arbitrary Python and thus must be enabled only on a trusted machine.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from threading import RLock
from typing import IO

from stratflow.utils.paths import resolve_app_paths


@dataclass(frozen=True)
class JupyterStatus:
    running: bool
    pid: int | None = None
    url: str = ""
    root: str = ""
    message: str = ""


class JupyterLabManager:
    """Own one loopback-only JupyterLab child; never kills external servers."""

    def __init__(self):
        self._lock = RLock()
        self._process: subprocess.Popen | None = None
        self._file: IO | None = None
        self._url = ""
        self._root = ""
        atexit.register(self.stop)

    def status(self) -> JupyterStatus:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return JupyterStatus(True, self._process.pid, self._url, self._root,
                                     "JupyterLab is running on this computer")
            if self._process is not None:
                self._cleanup()
            return JupyterStatus(False, message="No JupyterLab process managed by StratFlow")

    def _cleanup(self) -> None:
        if self._file:
            self._file.close()
        self._file, self._process, self._url, self._root = None, None, "", ""

    def start(self, root: str | Path, *, enabled: bool, port: int = 0) -> JupyterStatus:
        """Start Jupyter only after the operator explicitly enables local launch."""
        if not enabled:
            raise PermissionError("Local Jupyter launch is disabled. Set tools.jupyter_launch_enabled=true "
                                  "on a trusted, locally hosted StratFlow installation.")
        with self._lock:
            existing = self.status()
            if existing.running:
                return existing
            if importlib.util.find_spec("jupyterlab") is None:
                raise RuntimeError("JupyterLab is not installed. Use pip install -e '.[notebooks]'")
            directory = Path(root).expanduser().resolve()
            if not directory.is_dir():
                raise ValueError(f"Configured Jupyter directory does not exist: {directory}")
            if not 0 <= port <= 65535:
                raise ValueError("Jupyter port must be 0 (automatic) or 1..65535")
            if port == 0:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = int(sock.getsockname()[1])
            token = secrets.token_urlsafe(28)
            env = os.environ.copy()
            env["JUPYTER_TOKEN"] = token
            env["BROWSER"] = "false"
            log_dir = resolve_app_paths(create=True).logs
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / "jupyterlab.log"
            # File may include token-bearing URLs: restrict to owner before writing.
            fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.chmod(log_file, 0o600)
                self._file = os.fdopen(fd, "w", encoding="utf-8")
                command = [sys.executable, "-m", "jupyterlab", "--no-browser",
                           "--ServerApp.ip=127.0.0.1", f"--ServerApp.port={port}",
                           "--ServerApp.port_retries=0", f"--ServerApp.root_dir={directory}",
                           "--ServerApp.allow_remote_access=False",
                           "--ServerApp.open_browser=False"]
                self._process = subprocess.Popen(command, cwd=directory, env=env,
                                                  stdout=self._file, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, shell=False)
            except Exception:
                if self._file:
                    self._file.close()
                self._file = None
                raise
            self._url = f"http://127.0.0.1:{port}/lab?token={token}"
            self._root = str(directory)
            return self.status()

    def stop(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=5)
            self._cleanup()


_MANAGER = JupyterLabManager()


def get_jupyter_manager() -> JupyterLabManager:
    """Return the app-process singleton shared by Streamlit sessions."""
    return _MANAGER


def resolve_jupyter_root(configured: str = "") -> Path:
    """Choose requested notebooks folder or portable checkout/user-workspace fallback."""
    if configured:
        return Path(configured).expanduser().resolve()
    source_notebooks = Path(__file__).resolve().parents[3] / "notebooks"
    if source_notebooks.is_dir():
        return source_notebooks
    workspace_notebooks = resolve_app_paths(create=True).home / "notebooks"
    workspace_notebooks.mkdir(parents=True, exist_ok=True)
    return workspace_notebooks
