"""Offline ingestion, persistence, retrieval and safe maintenance tests."""

from io import BytesIO
import sqlite3

import numpy as np
import pytest

from stratflow.clients.embedding import EmbeddingClient
from stratflow.config import RAGSettings
from stratflow.processor.index import DEFAULT_DOCUMENT_TYPES, SQLiteDocumentIndex
from stratflow.tools.documents import document_files, extract_document


class FakeEmbeddings(EmbeddingClient):
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray([[text.lower().count("risk") + 1.0,
                            text.lower().count("revenue") + 1.0,
                            1.0] for text in texts])


@pytest.fixture
def index(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = RAGSettings(sqlite_path=str(tmp_path / "index.sqlite3"), chunk_size=120,
                           chunk_overlap=15)
    with SQLiteDocumentIndex(settings) as store:
        yield store


def test_markdown_ingestion_dedup_search_and_delete(index):
    embedding = FakeEmbeddings()
    raw = b"Risk assessment\nCredit risk is elevated. Revenue is resilient. " * 9
    first = index.ingest("research.md", raw, embedding, embedding_model="testing/one")
    assert first["chunks"] >= 2
    assert index.ingest("research.md", raw, embedding,
                        embedding_model="testing/one")["status"] == "unchanged"
    assert len(index.list_documents()) == 1
    hits = index.search("credit risk", embedding, embedding_model="testing/one", k=3)
    assert hits and hits[0].document == "research.md"
    assert "research.md" in hits[0].citation
    assert not index.search("credit risk", embedding, embedding_model="testing/two")
    original = index.original_path(first["id"])
    assert original is not None and original.read_bytes() == raw
    assert index.delete_document(first["id"]) is True
    assert not original.exists()
    assert index.delete_document(first["id"]) is False


def test_reindex_after_embedding_model_change(index):
    embedding = FakeEmbeddings()
    raw = b"Anomaly detection methodology and model risk limitations."
    first = index.ingest("../methods.txt", raw, embedding, embedding_model="version1")
    second = index.ingest("methods.txt", raw, embedding, embedding_model="version2")
    assert first["id"] == second["id"]
    assert second["status"] == "updated"
    assert not index.search("model risk", embedding, embedding_model="version1")
    assert index.search("model risk", embedding, embedding_model="version2")
    assert index.original_path(second["id"]).is_file()


def test_document_extractors_and_batch_filter(tmp_path):
    assert "FX" in extract_document("context.md", b"FX volatility")[0].text
    rows = extract_document("prices.csv", b"date,value\n2026-01-01,1.1\n")
    assert "date: 2026-01-01" in rows[0].text
    from docx import Document
    word = Document()
    word.add_heading("Market outlook", 1)
    word.add_paragraph("Earnings outlook worsened")
    payload = BytesIO()
    word.save(payload)
    assert "Earnings outlook" in extract_document("report.docx", payload.getvalue())[0].text
    (tmp_path / "a.md").write_text("test", encoding="utf-8")
    (tmp_path / "b.exe").write_text("bad", encoding="utf-8")
    assert [path.name for path in document_files(tmp_path)] == ["a.md"]
    with pytest.raises(ValueError, match="Unsupported format"):
        extract_document("file.exe", b"abc")


def test_document_types_persist_and_can_be_assigned_without_reembedding(index):
    embedding = FakeEmbeddings()
    assert set(DEFAULT_DOCUMENT_TYPES).issubset(index.list_document_types())
    index.add_document_type("Desk Commentary")
    info = index.ingest("note.md", b"Trading risk is rising", embedding,
                        embedding_model="testing/one", document_type="Desk Commentary")
    assert index.list_documents(scope="main")[0]["document_type"] == "Desk Commentary"
    with pytest.raises(ValueError, match="in use"):
        index.delete_document_type("Desk Commentary")
    assert index.set_document_type([info["id"]], "Market Risk View") == 1
    assert index.list_documents(scope="main")[0]["document_type"] == "Market Risk View"
    assert index.delete_document_type("Desk Commentary") is True
    assert index.list_document_types() == sorted(index.list_document_types(), key=str.lower)
    # The type assignment is recorded in SQLite, not held in an in-memory UI list.
    with SQLiteDocumentIndex(index.settings) as reopened:
        assert reopened.list_documents(scope="main")[0]["document_type"] == "Market Risk View"
        assert "Desk Commentary" not in reopened.list_document_types()


def test_bulk_delete_preserves_unselected_documents(index):
    embedding = FakeEmbeddings()
    ids = [index.ingest(f"document_{n}.md", f"Risk document {n}".encode(), embedding,
                        embedding_model="testing/one")["id"] for n in range(3)]
    assert sum(index.delete_document(identifier) for identifier in ids[:2]) == 2
    assert [record["id"] for record in index.list_documents(scope="main")] == [ids[2]]


def test_separate_reference_scope_same_name_and_bulk_reindex(index):
    embedding = FakeEmbeddings()
    main = index.ingest("view.md", b"Market risk is elevated", embedding,
                        embedding_model="model-a", document_type="Market Risk View")
    reference = index.ingest("view.md", b"Revenue growth is strong", embedding,
                             embedding_model="model-a", scope="reference")
    assert reference["id"] != main["id"]
    assert reference["document_type"] == "Reference Document"
    assert len(index.list_documents(scope="main")) == 1
    assert len(index.list_documents(scope="reference")) == 1
    assert index.search("revenue", embedding, embedding_model="model-a",
                        document_types=["Research Note"]) == []
    main_hits = index.search("risk", embedding, embedding_model="model-a")
    assert main_hits and all(hit.scope == "main" for hit in main_hits)
    ref_hits = index.search("revenue", embedding, embedding_model="model-a",
                            scope="reference")
    assert ref_hits and all(hit.scope == "reference" for hit in ref_hits)
    result = index.reindex_documents([main["id"], reference["id"]], embedding,
                                     embedding_model="model-b")
    assert len(result) == 2 and all(item["status"] == "updated" for item in result)
    assert index.search("risk", embedding, embedding_model="model-b")
    assert index.search("revenue", embedding, embedding_model="model-b",
                        scope="reference")
    assert not index.search("risk", embedding, embedding_model="model-a")
    assert index.original_path(main["id"]).is_file()
    assert index.original_path(reference["id"]).is_file()
    assert index.delete_document(reference["id"])
    assert index.list_documents(scope="main")
    with pytest.raises(ValueError, match="unknown document"):
        index.set_document_type(["not-an-id"], "Research Note")


def test_legacy_index_schema_is_migrated_without_losing_embeddings(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL,
                checksum TEXT NOT NULL, embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL, chunk_count INTEGER NOT NULL
            );
            CREATE TABLE chunks (
                document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                page INTEGER NOT NULL, content TEXT NOT NULL, vector_json TEXT NOT NULL,
                PRIMARY KEY(document_id, ordinal),
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            );
            INSERT INTO documents VALUES('legacy-id','old.md','sum','testing/one','2025-01-01',1);
            INSERT INTO chunks VALUES('legacy-id',1,1,'Historical model risk', '[2,1,1]');
        """)
    with SQLiteDocumentIndex(RAGSettings(sqlite_path=str(path))) as store:
        rows = store.list_documents(scope="main")
        assert len(rows) == 1
        assert rows[0]["id"] == "legacy-id"
        assert rows[0]["document_type"] == "Reference Document"
        assert rows[0]["file_type"] == "md"
        assert store.search("risk", FakeEmbeddings(), embedding_model="testing/one")
    with SQLiteDocumentIndex(RAGSettings(sqlite_path=str(path))) as store:
        assert len(store.list_documents()) == 1  # migration is idempotent



def test_index_metadata_is_persisted_with_summary_and_vector_backend(index):
    raw = (b"Market risk increased after interest rate volatility accelerated. "
           b"Credit spreads widened while equities declined.")
    result = index.ingest("risk_view.md", raw, FakeEmbeddings(),
                          embedding_model="ollama/nomic-embed-text",
                          document_type="Market Risk View")
    metadata = index.get_document_metadata(result["id"])
    assert metadata is not None
    assert metadata["name"] == "risk_view.md"
    assert metadata["document_type"] == "Market Risk View"
    assert metadata["file_type"] == "md"
    assert metadata["embedding_model"] == "ollama/nomic-embed-text"
    assert metadata["vector_storage_backend"] == "sqlite_json"
    assert metadata["vector_storage_library"] == "sqlite3"
    assert metadata["vector_search_library"] == "numpy"
    assert metadata["vector_type"] == "dense"
    assert metadata["distance_metric"] == "cosine"
    assert metadata["vector_dimensions"] == 3
    assert metadata["file_size_bytes"] == len(raw)
    assert metadata["chunk_count"] >= 1
    assert metadata["indexed_at"]
    assert metadata["summary_method"] == "extractive"
    assert "Market risk increased" in metadata["summary_text"]
    assert index.list_documents()[0]["summary_text"] == metadata["summary_text"]


def test_cascade_deletes_document_chunks_and_index_metadata(index):
    embedding = FakeEmbeddings()
    one = index.ingest("a.md", b"Market risk is up.", embedding,
                       embedding_model="test/embedding")
    two = index.ingest("b.md", b"Revenue is stable.", embedding,
                       embedding_model="test/embedding")
    original = index.original_path(one["id"])
    tables = ("documents", "chunks", "document_index_metadata")
    assert all(index.connection.execute(
        f"SELECT count(*) FROM {table} WHERE {('id' if table == 'documents' else 'document_id')}=?",
        (one["id"],)).fetchone()[0] == 1 for table in tables)
    assert index.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    fk_details = index.connection.execute(
        "PRAGMA foreign_key_list(document_index_metadata)").fetchall()
    assert any(row["table"] == "documents" and row["on_delete"] == "CASCADE"
               for row in fk_details)
    assert index.delete_document(one["id"]) is True
    assert not original.exists()
    assert index.get_document_metadata(one["id"]) is None
    for table in tables:
        column = "id" if table == "documents" else "document_id"
        assert index.connection.execute(
            f"SELECT count(*) FROM {table} WHERE {column}=?", (one["id"],),
        ).fetchone()[0] == 0
    assert index.get_document_metadata(two["id"]) is not None
    assert not index.connection.execute("PRAGMA foreign_key_check").fetchall()


def test_reindex_updates_metadata_preserving_human_approved_summary(index):
    embedding = FakeEmbeddings()
    raw = b"A document about market risk."
    result = index.ingest("test.txt", raw, embedding, embedding_model="old")
    old = index.get_document_metadata(result["id"])
    assert index.update_document_summary(result["id"], "Reviewed synopsis.")
    changed = index.ingest("test.txt", raw, embedding, embedding_model="new", force=True)
    new = index.get_document_metadata(changed["id"])
    assert changed["id"] == result["id"]
    assert new["embedding_model"] == "new"
    assert new["indexed_at"] >= old["indexed_at"]
    assert new["file_size_bytes"] == len(raw)
    assert new["summary_method"] == "manual"
    assert new["summary_text"] == "Reviewed synopsis."
    assert index.connection.execute(
        "SELECT count(*) FROM document_index_metadata WHERE document_id=?",
        (changed["id"],),
    ).fetchone()[0] == 1
    index.ingest("test.txt", b"Updated document meaning.", embedding,
                 embedding_model="new", force=True)
    latest = index.get_document_metadata(changed["id"])
    assert latest["summary_method"] == "extractive"
    assert "Updated document" in latest["summary_text"]


def test_optional_llm_summary_can_be_stored_without_llm_in_indexing(index):
    embedding = FakeEmbeddings()
    result = index.ingest(
        "outlook.md", b"A long and detailed market outlook.", embedding,
        embedding_model="testing", summary_text="LLM-produced approved summary.",
        summary_model="deepseek/deepseek-chat",
    )
    data = index.get_document_metadata(result["id"])
    assert data["summary_text"] == "LLM-produced approved summary."
    assert data["summary_method"] == "llm"
    assert data["summary_model"] == "deepseek/deepseek-chat"
    with SQLiteDocumentIndex(index.settings) as reopened:
        assert reopened.get_document_metadata(result["id"])["summary_text"] == data["summary_text"]
    with pytest.raises(ValueError, match="requires summary_text"):
        index.ingest("another.md", b"Data.", embedding,
                     embedding_model="testing", summary_model="deepseek/deepseek-chat")


def test_failed_embedding_reindex_keeps_previous_chunks_and_metadata(index):
    class Failure(EmbeddingClient):
        def embed_documents(self, texts):
            raise RuntimeError("Simulated embedding outage")

    original = index.ingest("resilient.md", b"Persisted risk analysis.", FakeEmbeddings(),
                            embedding_model="old-model")
    before = index.get_document_metadata(original["id"])
    with pytest.raises(RuntimeError, match="outage"):
        index.ingest("resilient.md", b"Persisted risk analysis.", Failure(),
                     embedding_model="new-model", force=True)
    after = index.get_document_metadata(original["id"])
    assert after == before
    assert index.search("risk", FakeEmbeddings(), embedding_model="old-model")
    assert index.connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_migration_backfills_metadata_for_prior_version(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    path = tmp_path / "prior.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL,
                checksum TEXT NOT NULL, embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL, chunk_count INTEGER NOT NULL,
                file_type TEXT NOT NULL, document_type TEXT NOT NULL,
                scope TEXT NOT NULL CHECK(scope IN ('main','reference')),
                UNIQUE(name, scope));
            CREATE TABLE chunks (
                document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                page INTEGER NOT NULL, content TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY(document_id, ordinal),
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE);
            INSERT INTO documents VALUES (
                'legacy', 'view.md', 'digest', 'old-model',
                '2026-01-01T00:00:00+00:00', 1, 'md', 'Market Risk View', 'main');
            INSERT INTO chunks VALUES ('legacy',1,1,'Old research text','[1,2,3]');
        """)
    settings = RAGSettings(sqlite_path=str(path))
    for _ in range(2):
        with SQLiteDocumentIndex(settings) as store:
            metadata = store.get_document_metadata("legacy")
            assert metadata["vector_dimensions"] == 3
            assert metadata["file_size_bytes"] == 0  # no archived original to inspect
            assert metadata["summary_method"] == "legacy_extractive"
            assert metadata["summary_text"] == "Old research text"
            assert store.search("risk", FakeEmbeddings(), embedding_model="old-model")
            assert not store.connection.execute("PRAGMA foreign_key_check").fetchall()
