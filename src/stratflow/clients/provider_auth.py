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

PROVIDERS = ("ollama", "openai", "anthropic", "azure", "deepseek", "github", "github_proxied", "custom")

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
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    # A user-level credential is stable across checkouts and wins over a
    # repository-local development credential.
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
    return None


def require_credential(provider: str, override: str | None = None) -> str | None:
    token = credential_for(provider, override)
    # LiteLLM's GitHub Copilot authenticator uses its own OAuth login and
    # persisted token, so an explicit GITHUB_TOKEN is optional.
    if provider not in {"ollama", "github", "github_proxied", "github_copilot"} and not token:
        names = ", ".join(TOKEN_ENV_NAMES.get(provider, ("STRATFLOW_CUSTOM_TOKEN",)))
        raise ValueError(f"Missing {provider} credentials. Configure {names} in ~/stratflow/.env "
                         "or use the masked token override in the dashboard.")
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
    if settings.provider != "github_proxied" and settings.proxy_mode != "px":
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
    github = (settings.provider in {"github", "github_proxied"} or
              getattr(settings, "model", "").startswith("github_copilot/"))
    with _PROXY_LOCK:
        url = proxy_url_for(settings)
        names = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                 "NO_PROXY", "no_proxy", "GITHUB_COPILOT_TOKEN_DIR", "GITHUB_COPILOT_ACCESS_TOKEN_FILE")
        previous = {name: os.environ.get(name) for name in names}
        from contextlib import nullcontext
        temp = (TemporaryDirectory(prefix="stratflow_copilot_")
                if github and github_token else nullcontext(None))
        try:
            with temp as token_dir:
                if token_dir:
                    directory = Path(token_dir)
                    directory.chmod(0o700)
                    token_file = directory / "access-token"
                    token_file.write_text(github_token.strip(), encoding="utf-8")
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
