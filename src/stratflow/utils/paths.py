"""User-scoped application directories, independent of the working directory."""

import os
from dataclasses import dataclass
from pathlib import Path


TOKEN_ENV_NAMES = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "azure": ("AZURE_API_KEY", "AZURE_OPENAI_API_KEY"),
    "deepseek": ("DEEPSEEK_TOKEN", "DEEPSEEK_API_KEY"),
    "github": ("GITHUB_TOKEN", "COPILOT_GITHUB_TOKEN"),
    "github_proxied": ("GITHUB_TOKEN", "COPILOT_GITHUB_TOKEN"),
    "custom": ("STRATFLOW_CUSTOM_TOKEN",),
}

_TOKEN_VARIABLES = frozenset(name for names in TOKEN_ENV_NAMES.values() for name in names)


@dataclass(frozen=True)
class AppPaths:
    home: Path
    data: Path
    reports: Path
    logs: Path
    uploads: Path
    documents: Path
    env_file: Path

    def ensure(self) -> "AppPaths":
        for directory in (self.home, self.data, self.reports, self.logs, self.uploads, self.documents):
            directory.mkdir(parents=True, exist_ok=True)
        return self


def resolve_app_paths(home: str | Path | None = None, *, create: bool = False) -> AppPaths:
    """Resolve ~/stratflow, or STRATFLOW_HOME; do not write unless create=True."""
    root = Path(home or os.getenv("STRATFLOW_HOME") or (Path.home() / "stratflow"))
    root = root.expanduser().resolve()
    result = AppPaths(
        home=root, data=root / "data", reports=root / "reports", logs=root / "logs",
        uploads=root / "uploads", documents=root / "documents",
        env_file=root / ".env",
    )
    return result.ensure() if create else result


def load_home_environment(home: str | Path | None = None) -> Path:
    """Load user-managed secrets/env without replacing process variables."""
    from dotenv import dotenv_values

    file = resolve_app_paths(home).env_file
    if file.is_file():
        for key, value in dotenv_values(file).items():
            if key not in _TOKEN_VARIABLES and value is not None:
                os.environ.setdefault(key, value)
    return file


def initialize_home(home: str | Path | None = None) -> AppPaths:
    """Create directories and a user-editable env template, never overwrite it."""
    paths = resolve_app_paths(home, create=True)
    if not paths.env_file.exists():
        template = Path(__file__).resolve().parents[3] / ".env.example"
        if template.is_file():
            paths.env_file.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            paths.env_file.write_text("STRATFLOW_PROFILE=dev\n", encoding="utf-8")
        if os.name != "nt":
            paths.env_file.chmod(0o600)
    return paths


def resolve_home_path(path: str | Path) -> str:
    """Interpret relative storage paths below the application home."""
    if str(path) == ":memory:":
        return ":memory:"
    value = Path(path).expanduser()
    if value.is_absolute():
        return str(value)
    return str(resolve_app_paths().home / value)
