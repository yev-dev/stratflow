"""Persistent, credential-safe cache for provider chat and embedding model lists."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Iterable

from stratflow.utils.paths import resolve_app_paths


class ModelCatalogue:
    """Cache provider-discovered model IDs; never cache credentials or responses."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (Path(path).expanduser() if path else
                     resolve_app_paths(create=True).cache / "model_catalogue.json")

    def _load(self) -> dict:
        if not self.path.is_file():
            return {}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def _save(self, value: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)

    @staticmethod
    def key(provider: str, endpoint: str | None, kind: str, credential: str | None) -> str:
        credential_hash = sha256((credential or "").encode("utf-8")).hexdigest()[:16]
        identity = f"{provider}|{endpoint or ''}|{kind}|{credential_hash}"
        return sha256(identity.encode("utf-8")).hexdigest()

    def get(self, provider: str, endpoint: str | None, kind: str,
            credential: str | None) -> tuple[str, ...] | None:
        key = self.key(provider, endpoint, kind, credential)
        entry = self._load().get(key)
        if not isinstance(entry, dict):
            return None
        models = entry.get("models")
        if not isinstance(models, list):
            return None
        clean = tuple(sorted({str(model).strip() for model in models if str(model).strip()}))
        return clean or None

    def put(self, provider: str, endpoint: str | None, kind: str,
            credential: str | None, models: Iterable[str]) -> tuple[str, ...]:
        clean = tuple(sorted({str(model).strip() for model in models if str(model).strip()}))
        data = self._load()
        data[self.key(provider, endpoint, kind, credential)] = {
            "provider": provider,
            "endpoint": endpoint,
            "kind": kind,
            "models": list(clean),
        }
        self._save(data)
        return clean

    def clear(self) -> None:
        if self.path.is_file():
            self.path.unlink()
