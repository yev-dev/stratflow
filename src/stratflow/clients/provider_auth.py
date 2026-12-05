"""Provider credential and corporate proxy routing for all stratflow LLM calls.

Credentials are passed per request and are never written to configuration/log files.
All inference and embeddings use LiteLLM. GitHub Copilot uses LiteLLM's
`github_copilot/` provider and its OAuth authenticator. Px runs as a local,
independently authenticated corporate proxy.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from dotenv import dotenv_values

from stratflow.utils.paths import TOKEN_ENV_NAMES, resolve_app_paths
from stratflow.monitoring.llm_trace import trace_event

PROVIDERS = ("ollama", "openai", "anthropic", "azure", "deepseek", "github", "custom")

# Proxy environment variables are process-global. Serialize every in-process
# LiteLLM call here (even direct calls), restoring the previous environment.
# For multi-user production, run distinct workers with fixed proxy configuration.
_PROXY_LOCK = threading.RLock()
_PX_LOCK = threading.RLock()
_PX_PROCESSES: dict[str, subprocess.Popen] = {}


def credential_for(provider: str, override: str | None = None) -> str | None:
    """Resolve credentials by override, environment, user .env, then workspace .env."""
    if override and override.strip():
        return override.strip()
    names = TOKEN_ENV_NAMES.get(provider, ())
    # A user-level credential is stable across checkouts and wins over a
    # process environment, while workspace .env is last.
    candidates = [resolve_app_paths().env_file]
    workspace_file = Path.cwd() / ".env"
    if workspace_file != candidates[0] and (Path.cwd() / "pyproject.toml").is_file():
        candidates.append(workspace_file)
    for source in candidates:
        if not source.is_file():
            continue
        values = dotenv_values(source)
        for name in names:
            val = (values.get(name) or "").strip()
            if val:
                return val
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    workspace_file = Path.cwd() / ".env"
    if workspace_file.is_file():
        values = dotenv_values(workspace_file)
        for name in names:
            val = (values.get(name) or "").strip()
            if val:
                return val
    return None


def require_credential(provider: str, override: str | None = None,
                       forward_api_token: bool | None = None) -> str | None:
    """Resolve credentials independently of api_key forwarding policy."""
    token = credential_for(provider, override)
    return token


def validate_proxy_url(value: str) -> tuple[str, int]:
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment):
        raise ValueError("Px local URL must be http://127.0.0.1:PORT (no credentials)")
    if not parsed.port or not 1024 <= parsed.port <= 65535:
        raise ValueError("Px local port must be between 1024 and 65535")
    return parsed.hostname, parsed.port


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.25):
            return True
    except OSError:
        return False


def _shutdown_px() -> None:
    with _PX_LOCK:
        for process in _PX_PROCESSES.values():
            if process.poll() is None:
                process.terminate()
        _PX_PROCESSES.clear()


atexit.register(_shutdown_px)


def ensure_px_running(*, local_url: str, upstream_proxy: str | None, auto_start: bool) -> str:
    """Ensure an existing Px listener or optionally launch one via px-proxy CLI.

    No user password is passed in command-line arguments. Configure upstream
    authentication using Px/OS SSO or its credential store.
    """
    host, port = validate_proxy_url(local_url)
    if _port_open(host, port):
        return local_url
    if not auto_start:
        raise RuntimeError(f"Px is not listening at {local_url}. Start `px --proxy=HOST:PORT "
                           f"--port={port} --hostonly`, or enable px_auto_start.")
    if not upstream_proxy:
        raise ValueError("px_upstream_proxy is required to auto-start Px")
    if not (upstream_proxy.startswith("http://") or upstream_proxy.startswith("https://")):
        # Px supports `proxyhost:port` without URL scheme.
        if ":" not in upstream_proxy:
            raise ValueError("px_upstream_proxy must be HOST:PORT or an HTTP(S) URL")
    if urlsplit(upstream_proxy if "://" in upstream_proxy else "http://" + upstream_proxy).password:
        raise ValueError("Do not put upstream proxy passwords in configuration")
    exe = shutil.which("px")
    if not exe:
        raise RuntimeError("Px executable not found. Install `pip install -e '.[corporate_proxy]'`")
    with _PX_LOCK:
        if _port_open(host, port):
            return local_url
        running = _PX_PROCESSES.get(local_url)
        if running is None or running.poll() is not None:
            process = subprocess.Popen(
                [exe, f"--proxy={upstream_proxy}", f"--port={port}", "--hostonly"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            _PX_PROCESSES[local_url] = process
        for _ in range(30):
            if _port_open(host, port):
                trace_event("corporate_proxy_ready", provider="px", status="ready")
                return local_url
            if _PX_PROCESSES[local_url].poll() is not None:
                break
            time.sleep(0.1)
    raise RuntimeError("Px did not start listening. Check corporate proxy/Px configuration")


def proxy_url_for(settings) -> str | None:
    if settings.provider == "github":
        return None
    if settings.proxy_mode != "px":
        return None
    return ensure_px_running(local_url=settings.px_local_url,
                             upstream_proxy=settings.px_upstream_proxy,
                             auto_start=settings.px_auto_start)


@contextmanager
def litellm_transport(settings, *, github_token: str | None = None):
    """Scope LiteLLM authentication and proxy settings to one model request.

    Copilot's LiteLLM authenticator expects an OAuth *access token file*, not
    an `api_key` parameter. If an OAuth token was supplied via `.env` or the UI,
    stage it in a private temporary token directory for just this request.
    Ordinary GitHub PATs are NOT interchangeable with a Copilot OAuth token.
    If no override is given, LiteLLM uses its normal cached device-flow login.

    This changes process-wide environment variables, so calls are serialized.
    For a multi-user server, use fixed-identity processes or worker isolation.
    """
    github = (settings.provider == "github" or
              getattr(settings, "model", "").startswith("github_copilot/"))
    with _PROXY_LOCK:
        url = proxy_url_for(settings)
        names = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                 "NO_PROXY", "no_proxy", "GITHUB_COPILOT_TOKEN_DIR", "GITHUB_COPILOT_ACCESS_TOKEN_FILE")
        previous = {name: os.environ.get(name) for name in names}
        from contextlib import nullcontext
        oauth_token = (github_token if github and github_token
                       and github_credential_kind(github_token) == "copilot_oauth" else None)
        temp = (TemporaryDirectory(prefix="stratflow_copilot_")
                if oauth_token else nullcontext(None))
        try:
            with temp as token_dir:
                if token_dir:
                    directory = Path(token_dir)
                    directory.chmod(0o700)
                    token_file = directory / "access-token"
                    token_file.write_text(oauth_token.strip(), encoding="utf-8")
                    token_file.chmod(0o600)
                    os.environ["GITHUB_COPILOT_TOKEN_DIR"] = token_dir
                    os.environ["GITHUB_COPILOT_ACCESS_TOKEN_FILE"] = token_file.name
                if url:
                    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                        os.environ[name] = url
                    for name in ("NO_PROXY", "no_proxy"):
                        os.environ[name] = "localhost,127.0.0.1"
                    trace_event("llm_transport", provider=settings.provider, status="px")
                yield
        finally:
            for name, old in previous.items():
                if old is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old


def github_copilot_status(token: str | None = None) -> dict:
    """Return non-secret GitHub Copilot login/cache status."""
    if token and token.strip():
        kind = github_credential_kind(token)
        if kind != "copilot_oauth":
            token = None
    try:
        from litellm.llms.github_copilot.authenticator import Authenticator
        auth = Authenticator()
        access_token_file = Path(auth.access_token_file)
        return {
            "logged_in": access_token_file.is_file() and access_token_file.stat().st_size > 0,
            "access_token_file": str(access_token_file),
        }
    except Exception as exc:
        return {"logged_in": False, "access_token_file": "", "error_type": type(exc).__name__}


def github_copilot_login(token: str | None = None) -> dict:
    """Run LiteLLM's foreground OAuth device flow once and return safe status."""
    if token and token.strip():
        kind = github_credential_kind(token)
        if kind == "copilot_oauth":
            return {"logged_in": True, "credential_source": "copilot_oauth", "action": "token_ready"}
        if kind in {"github_pat", "github_token"}:
            token = None
    try:
        from litellm.llms.github_copilot.authenticator import Authenticator
        auth = Authenticator()
        auth.get_access_token()
        status = github_copilot_status()
        status["action"] = "device_login_completed"
        return status
    except Exception as exc:
        return {
            "logged_in": False,
            "access_token_file": "",
            "action": "device_login_failed",
            "error_type": type(exc).__name__,
        }


def github_credential_kind(token: str | None) -> str:
    """Classify credentials without exposing values or normalizing GitHub PATs."""
    if not token:
        return "none"
    value = token.strip()
    if value.startswith("github_pat_"):
        return "github_pat"
    if value.startswith("ghp_") or value.startswith("gho_"):
        return "github_token"
    return "copilot_oauth"
