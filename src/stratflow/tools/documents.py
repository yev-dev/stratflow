"""Controlled extraction of supported local knowledge-base formats."""

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path

SUPPORTED_DOCUMENT_TYPES = {".pdf", ".docx", ".md", ".txt", ".csv"}


@dataclass(frozen=True)
class TextPart:
    text: str
    page: int = 1


def extract_document(name: str, raw: bytes, *, max_upload_mb: int = 15) -> list[TextPart]:
    """Decode PDF, Word, Markdown, text or CSV to searchable, sourced passages."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_DOCUMENT_TYPES:
        raise ValueError(f"Unsupported format {ext!r}; use PDF, DOCX, MD, TXT or CSV")
    if len(raw) > max_upload_mb * 1024 * 1024:
        raise ValueError(f"Document exceeds {max_upload_mb} MB limit")
    if not raw:
        raise ValueError("Cannot index an empty file")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(raw))
        if len(reader.pages) > 500:
            raise ValueError("PDF exceeds 500-page ingestion limit")
        parts = [TextPart(page.extract_text() or "", n)
                 for n, page in enumerate(reader.pages, start=1)]
    elif ext == ".docx":
        from docx import Document

        document = Document(BytesIO(raw))
        lines = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        parts = [TextPart("\n".join(lines))]
    elif ext == ".csv":
        import pandas as pd

        frame = pd.read_csv(StringIO(raw.decode("utf-8-sig")))
        if frame.empty:
            return []
        # Embed column-labelled rows: a model can retrieve figures by measure/date.
        lines = [" | ".join(f"{col}: {value}" for col, value in zip(frame.columns, row))
                 for row in frame.itertuples(index=False, name=None)]
        parts = [TextPart("\n".join(lines[start:start + 25]))
                 for start in range(0, len(lines), 25)]
    else:
        parts = [TextPart(raw.decode("utf-8-sig"))]
    return [p for p in parts if p.text.strip()]


def document_files(directory: str | Path, *, max_files: int = 100) -> list[Path]:
    """Enumerate regular files without following directory symlinks."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    matches = sorted(p for p in root.iterdir()
                     if p.is_file() and not p.is_symlink()
                     and p.suffix.lower() in SUPPORTED_DOCUMENT_TYPES)
    if len(matches) > max_files:
        raise ValueError(f"Batch contains over {max_files} supported files")
    return matches
