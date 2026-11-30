"""Two-stage document indexing, retrieval, budget and integrity invariants."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from stratflow.clients.embedding import EmbeddingClient
from stratflow.config import RAGSettings
from stratflow.processor.index import SQLiteDocumentIndex


class SpyEmbedding(EmbeddingClient):
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        def vector(text: str):
            lower = text.lower()
            if "credit" in lower:
                return [1., 0., 0.]
            if "revenue" in lower:
                return [0., 1., 0.]
            return [0., 0., 1.]
        return np.asarray([vector(text) for text in texts], dtype=float)


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = RAGSettings(sqlite_path=str(tmp_path / "insights.sqlite3"),
                           chunk_size=100, chunk_overlap=10, summary_top_n=1)
    with SQLiteDocumentIndex(settings) as index:
        yield index


def populate(index, model):
    names = []
    for name, text in (("credit.md", "Credit spreads and credit risk. " * 9),
                       ("revenue.md", "Revenue guidance and revenue forecasts. " * 9)):
        names.append(index.ingest(name, text.encode(), model,
                                  embedding_model="test/model")["id"])
    return names


def test_only_summary_is_embedded_during_ingestion(library):
    embed = SpyEmbedding()
    ids = populate(library, embed)
    assert len(embed.calls) == 2
    assert [len(call) for call in embed.calls] == [1, 1]
    assert all(call[0] for call in embed.calls)
    for document_id in ids:
        metadata = library.get_document_metadata(document_id)
        assert metadata["summary_embedding_dimensions"] == 3
        assert metadata["full_text_status"] == "pending"
        assert metadata["summary_embedding_model"] == "test/model"
    assert library.connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE vector_json != ''").fetchone()[0] == 0


def test_summary_shortlist_limits_fulltext_embedding(library):
    embed = SpyEmbedding()
    ids = populate(library, embed)
    hits = library.search("credit", embed, embedding_model="test/model", k=4)
    assert hits and {hit.document_id for hit in hits} == {ids[0]}
    assert library.last_retrieval["shortlisted"] == 1
    assert library.last_retrieval["eligible"] == 2
    rows = library.connection.execute(
        "SELECT document_id, status FROM fulltext_index_state ORDER BY document_id"
    ).fetchall()
    assert {row["document_id"]: row["status"] for row in rows} == {
        ids[0]: "ready", ids[1]: "pending",
    }
    before = len(embed.calls)
    library.search("credit", embed, embedding_model="test/model", k=4)
    # Repeated search needs only the query vector; no re-embedding of passages.
    assert len(embed.calls) == before + 1
    assert len(embed.calls[-1]) == 1


def test_full_scan_override_indexes_all_eligible_docs(library):
    embed = SpyEmbedding()
    ids = populate(library, embed)
    hits = library.search("credit", embed, embedding_model="test/model", k=25,
                          full_scan=True)
    assert {hit.document_id for hit in hits} == set(ids)
    assert library.last_retrieval["mode"] == "full_scan"
    assert library.last_retrieval["shortlisted"] == 2
    assert library.connection.execute(
        "SELECT COUNT(*) FROM fulltext_index_state WHERE status='ready'"
    ).fetchone()[0] == 2


def test_manual_summary_change_triggers_one_vector_refresh(library):
    embed = SpyEmbedding()
    ids = populate(library, embed)
    old = library.get_document_metadata(ids[0])["summary_embedding_model"]
    assert old == "test/model"
    assert library.update_document_summary(ids[0], "New revenue outlook and revenue data")
    assert library.get_document_metadata(ids[0])["summary_embedding_model"] is None
    library.search_document_summaries("revenue", embed, embedding_model="test/model", k=2)
    assert library.get_document_metadata(ids[0])["summary_embedding_model"] == "test/model"
    assert library.connection.execute(
        "SELECT COUNT(*) FROM chunks WHERE vector_json != ''").fetchone()[0] == 0


def test_delete_cascades_two_stage_tables(library):
    embed = SpyEmbedding()
    ids = populate(library, embed)
    library.search("credit", embed, embedding_model="test/model", k=2)
    assert library.delete_document(ids[0])
    for table in ["documents", "chunks", "document_index_metadata",
                  "summary_embeddings", "fulltext_index_state"]:
        assert library.connection.execute(
            f"SELECT COUNT(*) FROM {table} WHERE " + (
                "id=?" if table == "documents" else "document_id=?"),
            (ids[0],)).fetchone()[0] == 0
    assert library.connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_retrieve_configured_full_scan_without_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = RAGSettings(sqlite_path=str(tmp_path / "i.db"),
                           chunk_size=100, chunk_overlap=10, retrieval_mode="full_scan", summary_top_n=1)
    embed = SpyEmbedding()
    with SQLiteDocumentIndex(settings) as index:
        ids = populate(index, embed)
        result = index.search("credit", embed, embedding_model="test/model", k=25)
        assert {hit.document_id for hit in result} == set(ids)


def test_invalid_retrieval_configuration():
    with pytest.raises(ValueError, match="retrieval mode"):
        RAGSettings(retrieval_mode="something_else")
    with pytest.raises(ValueError, match="summary_top_n"):
        RAGSettings(summary_top_n=0)

class FakeQdrantStore:
    """Pure in-memory Qdrant-contract spy, no external server required."""
    def __init__(self):
        self.records = {}
        self.deleted = []
        self.closed = False
        self.fail_delete = False

    def collection(self, embedding_model, dimension):
        return f"fake-{embedding_model.replace('/', '_')}-{dimension}"

    def upsert_document(self, collection, document_id, rows, vectors):
        self.records[(collection, document_id)] = [
            (row, vector) for row, vector in zip(rows, vectors)
        ]

    def search(self, collection, vector, document_ids, limit):
        matches = []
        for document_id in document_ids:
            for row, v in self.records.get((collection, document_id), []):
                similarity = float(np.dot(v, vector) /
                                   (np.linalg.norm(v) * np.linalg.norm(vector)))
                matches.append({"document_id": document_id, "ordinal": row["ordinal"],
                                "page": row["page"], "content": row["content"],
                                "similarity": similarity})
        return sorted(matches, key=lambda row: -row["similarity"])[:limit]

    def delete_document(self, collection, document_id):
        if self.fail_delete:
            raise RuntimeError("Remote store unavailable")
        self.records.pop((collection, document_id), None)
        self.deleted.append((collection, document_id))

    def close(self):
        self.closed = True


def test_qdrant_is_used_as_configured_second_stage_and_cleaned_up(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = RAGSettings(sqlite_path=str(tmp_path / "index.db"),
                           chunk_size=100, chunk_overlap=10,
                           full_text_backend="qdrant", summary_top_n=1)
    spy = FakeQdrantStore()
    embed = SpyEmbedding()
    with SQLiteDocumentIndex(settings) as store:
        store._qdrant = spy
        ids = populate(store, embed)
        assert not spy.records, "Ingestion must not embed passages remotely"
        hits = store.search("credit", embed, embedding_model="test/model")
        assert hits and {hit.document_id for hit in hits} == {ids[0]}
        assert len(spy.records) == 1
        assert store.get_document_metadata(ids[0])["full_text_backend"] == "qdrant"
        assert store.get_document_metadata(ids[1])["full_text_status"] == "pending"
        assert store.delete_document(ids[0])
        assert not spy.records
        assert spy.deleted[0][1] == ids[0]
    assert spy.closed


def test_qdrant_deletion_failure_keeps_sqlite_document(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = RAGSettings(sqlite_path=str(tmp_path / "index.db"),
                           chunk_size=100, chunk_overlap=10,
                           full_text_backend="qdrant")
    spy = FakeQdrantStore()
    embed = SpyEmbedding()
    with SQLiteDocumentIndex(settings) as store:
        store._qdrant = spy
        doc = store.ingest("credit.md", b"Credit risk outlook", embed,
                           embedding_model="test/model")
        store.search("credit", embed, embedding_model="test/model")
        spy.fail_delete = True
        with pytest.raises(RuntimeError, match="Remote store"):
            store.delete_document(doc["id"])
        assert store.get_document_metadata(doc["id"]) is not None
