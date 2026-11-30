"""PDF retrieval tests avoid external model and PDF API calls."""

import numpy as np
import pytest

from stratflow.clients.embedding import EmbeddingClient
from stratflow.documents import PDFProcessor, split_document_text
from stratflow.stores.numpy_store import NumpyVectorStore


class FakeEmbedding(EmbeddingClient):
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array([[float(len(text)), float(text.count("bond"))]
                         for text in texts], dtype=float)


def test_text_chunking_overlap():
    chunks = split_document_text("A" * 260, chunk_size=120, overlap=20)
    assert [len(chunk) for chunk in chunks] == [120, 120, 60]
    with pytest.raises(ValueError):
        split_document_text("test", chunk_size=100, overlap=100)


def test_document_search_across_multiple_ingests():
    processor = PDFProcessor(FakeEmbedding(), NumpyVectorStore(),
                             chunk_size=150, overlap=20)
    with pytest.raises(RuntimeError, match="Index"):
        processor.search("anything")
    assert processor.ingest_text("bond market curve", source="market.pdf", page=2) == 1
    assert processor.ingest_text("equity and FX volatility", source="risk.pdf") == 1
    matches = processor.search("bond", source="market.pdf")
    assert len(matches) == 1
    assert matches[0].source == "market.pdf"
    assert matches[0].page == 2
    assert "bond" in matches[0].content
    assert processor.search("query", source="unknown.pdf") == []
