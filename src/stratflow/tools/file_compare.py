"""Compare two files and produce a readable, downloadable difference report."""

import json
from dataclasses import dataclass
from difflib import unified_diff
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class FileComparisonReport:
    left_name: str
    right_name: str
    identical: bool
    summary: dict[str, Any]
    unified_diff: str

    def to_markdown(self) -> str:
        stats = "\n".join(f"- **{name}:** {value}" for name, value in self.summary.items())
        return (
            f"# File comparison: {self.left_name} vs {self.right_name}\n\n"
            f"Identical: **{self.identical}**\n\n{stats}\n\n"
            f"## Unified difference\n\n```diff\n{self.unified_diff}\n```\n"
        )


def _read_content(name: str, raw: bytes) -> tuple[str, dict[str, Any]]:
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(BytesIO(raw))
        detail = {"rows": len(frame), "columns": list(frame.columns),
                  "missing_cells": int(frame.isna().sum().sum())}
        return frame.to_csv(index=False), detail
    if suffix == ".json":
        parsed = json.loads(raw.decode("utf-8-sig"))
        return json.dumps(parsed, indent=2, sort_keys=True, ensure_ascii=False), {}
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(raw))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(f"=== page {i} ===\n{page}"
                           for i, page in enumerate(pages, start=1)), {"pages": len(pages)}
    if suffix in {".txt", ".md", ".log"}:
        return raw.decode("utf-8-sig", errors="replace"), {}
    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")


def compare_files(
    left_name: str, left_data: bytes, right_name: str, right_data: bytes,
    *, max_diff_lines: int = 1000,
) -> FileComparisonReport:
    """Compare CSV, JSON, text, Markdown or text-extractable PDF files.

    CSV rows are compared in their input order. To compare relational datasets
    independent of row order, first sort both CSVs by a stable business key.
    """
    if not left_name or not right_name:
        raise ValueError("Both filenames are required")
    left_text, left_meta = _read_content(left_name, left_data)
    right_text, right_meta = _read_content(right_name, right_data)
    same = left_text == right_text
    lines = list(unified_diff(
        left_text.splitlines(), right_text.splitlines(),
        fromfile=left_name, tofile=right_name, lineterm="",
    ))
    added = sum(line.startswith("+") and not line.startswith("+++")
                for line in lines)
    removed = sum(line.startswith("-") and not line.startswith("---")
                  for line in lines)
    summary: dict[str, Any] = {
        "changed": not same, "added_lines": added, "removed_lines": removed,
        "left_bytes": len(left_data), "right_bytes": len(right_data),
    }
    if left_meta:
        summary["left_structure"] = left_meta
    if right_meta:
        summary["right_structure"] = right_meta
    if max_diff_lines < 1:
        raise ValueError("max_diff_lines must be positive")
    truncated = len(lines) > max_diff_lines
    diff_text = "\n".join(lines[:max_diff_lines])
    if truncated:
        diff_text += f"\n... truncated {len(lines) - max_diff_lines} additional diff lines"
    return FileComparisonReport(
        left_name=left_name, right_name=right_name, identical=same,
        summary=summary, unified_diff=diff_text,
    )
