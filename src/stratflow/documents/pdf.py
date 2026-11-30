"""Small, backend-independent PDF semantic index.

The same embedding factory used by numeric-window experiments supports PDF
text extraction and retrieval. This example retains source text in the vector
metadata, so only index trusted, appropriately classified documents.
"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np

from stratflow.clients.embedding import EmbeddingClient
from stratflow.stores.base import VectorStore


def split_document_text(text: str, chunk_size: int = 1100, overlap: int = 150) -> list[str]:
    """Sliding character chunks; overlap preserves cross-boundary references."""
    if chunk_size < 100 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be >=100 and overlap < chunk_size")
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    stride = chunk_size - overlap
    for start in range(0, len(text), stride):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


@dataclass(frozen=True)
class PDFHit:
    source: str
    page: int
    content: str
    distance: float


class PDFProcessor:
    """Parse PDFs, embed their chunks via LiteLLM and search by similarity.

    Call ingest_pdf / ingest_text before search. Existing vectors are rebuilt
    when another document is ingested to honour VectorStore.upsert's contract.
    """

    def __init__(self, embedding_client: EmbeddingClient, store: VectorStore,
                 *, chunk_size: int = 1100, overlap: int = 150):
        split_document_text("", chunk_size, overlap)  # validate parameters
        self.embedding_client = embedding_client
        self.store = store
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._entries: list[dict] = []

    def ingest_text(self, text: str, *, source: str, page: int = 1) -> int:
        if not source:
            raise ValueError("Document source is required")
        chunks = split_document_text(text, self.chunk_size, self.overlap)
        if not chunks:
            return 0
        self._entries.extend(
            {"source": source, "page": page, "content": chunk} for chunk in chunks
        )
        vectors = self.embedding_client.embed_documents(
            [entry["content"] for entry in self._entries]
        )
        self.store.upsert(vectors, self._entries)
        return len(chunks)

    def ingest_pdf(self, raw_pdf: bytes, *, source: str) -> int:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(raw_pdf))
        new_chunks = 0
        for number, page in enumerate(reader.pages, start=1):
            new_chunks += self.ingest_text(page.extract_text() or "", source=source,
                                           page=number)
        return new_chunks

    def search(self, question: str, *, k: int = 5, source: str | None = None) -> list[PDFHit]:
        if not self._entries:
            raise RuntimeError("Index one or more documents before searching")
        if k < 1:
            raise ValueError("k must be positive")
        vector = np.asarray(self.embedding_client.embed_query(question), dtype=float)
        hits = self.store.query(vector, k=k, filters={"source": source} if source else None)
        return [PDFHit(
            source=str(hit.metadata["source"]),
            page=int(hit.metadata["page"]),
            content=str(hit.metadata["content"]),
            distance=hit.distance,
        ) for hit in hits]
