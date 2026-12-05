"""Rotating local application and safe LLM-trace logs.

No root-logger changes; avoids logging untrusted document/market-data contents.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from stratflow.utils.paths import resolve_home_path


def configure_logging(settings: Any = None) -> dict[str, Path]:
    """Idempotently set up ~/stratflow/logs for CLI, notebooks and Streamlit."""
    enabled = getattr(settings, "enabled", True)
    folder = Path(resolve_home_path(getattr(settings, "directory", "logs")))
    files = {"app": folder / "app.log", "trace": folder / "llm_trace.jsonl"}
    if not enabled:
        for logger_name in ("stratflow.app", "stratflow.trace"):
            logger = logging.getLogger(logger_name)
            for handler in list(logger.handlers):
                if getattr(handler, "_stratflow_managed", False):
                    logger.removeHandler(handler)
                    handler.close()
        return files
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        logger = logging.getLogger("stratflow.app" if name == "app" else "stratflow.trace")
        logger.propagate = False
        logger.setLevel(getattr(logging, getattr(settings, "level", "INFO").upper()))
        max_bytes = getattr(settings, "max_bytes", 2_000_000)
        backup_count = getattr(settings, "backup_count", 5)
        old_handlers = [h for h in logger.handlers if getattr(h, "_stratflow_managed", False)]
        if (len(old_handlers) == 1
                and Path(old_handlers[0].baseFilename) == path.resolve()
                and old_handlers[0].maxBytes == max_bytes
                and old_handlers[0].backupCount == backup_count):
            continue
        for handler in old_handlers:
            logger.removeHandler(handler)
            handler.close()
        handler = RotatingFileHandler(
            path, maxBytes=max_bytes, backupCount=backup_count,
            encoding="utf-8", delay=False,
        )
        handler._stratflow_managed = True
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s"
            if name == "app" else "%(message)s"
        ))
        logger.addHandler(handler)
    if os.getenv("STRATFLOW_DEBUG_LLM") == "1":
        for logger_name in ("stratflow.app", "stratflow.trace"):
            logger = logging.getLogger(logger_name)
            if not any(getattr(h, "_stratflow_terminal", False) for h in logger.handlers):
                stream = logging.StreamHandler()
                stream._stratflow_terminal = True
                stream.setFormatter(logging.Formatter(
                    "STRATFLOW_TRACE %(message)s"
                    if logger_name == "stratflow.trace"
                    else "STRATFLOW_APP %(message)s"
                ))
                logger.addHandler(stream)
    return files
