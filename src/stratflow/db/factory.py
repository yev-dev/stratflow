"""Storage backend factory; future PostgreSQL adapters implement DBStore."""

from stratflow.config import DatabaseSettings

from .base import DBStore
from .sqlite_store import SQLiteDBStore


def create_db_store(config: DatabaseSettings) -> DBStore:
    if config.backend == "sqlite":
        return SQLiteDBStore(config.sqlite_path)
    raise ValueError(f"Unsupported database backend: {config.backend}")
