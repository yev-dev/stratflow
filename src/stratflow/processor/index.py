"""Persistent, swappable document retrieval index; SQLite is the initial backend."""

import hashlib
import json
import sqlite3
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stratflow.clients.embedding import EmbeddingClient
from stratflow.config import RAGSettings
from stratflow.documents.pdf import split_document_text
from stratflow.tools.documents import extract_document
from stratflow.utils.paths import resolve_app_paths

DEFAULT_DOCUMENT_TYPES = (
    "Market Risk View", "Research Note", "Market Analysis", "Reference Document",
)
DOCUMENT_SCOPES = ("main", "reference")
# Document embeddings currently live inside SQLite as JSON-encoded dense arrays.
# Similarity queries use NumPy cosine calculations, not Qdrant.
VECTOR_STORAGE_BACKEND = "sqlite_json"
VECTOR_STORAGE_LIBRARY = "sqlite3"
VECTOR_SEARCH_LIBRARY = "numpy"
VECTOR_TYPE = "dense"
VECTOR_DISTANCE_METRIC = "cosine"


def extractive_document_summary(passages: list[str], *, max_chars: int = 700) -> str:
    """Build an offline, clearly labelled extractive synopsis; no LLM call or extra tokens."""
    text = re.sub(r"\s+", " ", " ".join(passages[:8])).strip()
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result = " ".join(sentences[:3]).strip()
    if len(result) > max_chars:
        result = result[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return result


@dataclass(frozen=True)
class SourceHit:
    document_id: str
    document: str
    page: int
    chunk: int
    text: str
    similarity: float
    scope: str = "main"
    document_type: str = "Reference Document"

    @property
    def citation(self) -> str:
        label = "Reference" if self.scope == "reference" else "Indexed"
        return f"[{label}] {self.document}, page {self.page}, passage {self.chunk}"


class DocumentIndex(ABC):
    @abstractmethod
    def ingest(self, name: str, raw: bytes, embeddings: EmbeddingClient,
               *, embedding_model: str, document_type: str | None = None,
               scope: str = "main", force: bool = False,
               summary_text: str | None = None,
               summary_model: str | None = None) -> dict[str, Any]: ...

    @abstractmethod
    def get_document_metadata(self, document_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def update_document_summary(self, document_id: str, summary_text: str,
                                *, summary_model: str | None = None) -> bool: ...

    @abstractmethod
    def search_document_summaries(self, query: str, embeddings: EmbeddingClient,
                                  *, embedding_model: str, k: int = 5,
                                  document_ids: list[str] | None = None,
                                  document_types: list[str] | None = None,
                                  scope: str = "main") -> list[dict[str, Any]]: ...

    @abstractmethod
    def search(self, query: str, embeddings: EmbeddingClient, *, embedding_model: str,
               k: int = 5, document_ids: list[str] | None = None,
               document_types: list[str] | None = None,
               scope: str = "main", full_scan: bool | None = None) -> list[SourceHit]: ...

    @abstractmethod
    def list_documents(self, *, scope: str | None = None,
                       document_types: list[str] | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def delete_document(self, document_id: str) -> bool: ...

    @abstractmethod
    def list_document_types(self) -> list[str]: ...

    @abstractmethod
    def add_document_type(self, name: str) -> str: ...

    @abstractmethod
    def delete_document_type(self, name: str) -> bool: ...

    @abstractmethod
    def reindex_documents(self, document_ids: list[str], embeddings: EmbeddingClient,
                          *, embedding_model: str) -> list[dict[str, Any]]: ...

    @abstractmethod
    def set_document_type(self, document_ids: list[str], document_type: str) -> int: ...


class SQLiteDocumentIndex(DocumentIndex):
    """Transactional document records and cosine-searchable embedding vectors."""

    def __init__(self, settings: RAGSettings):
        self.settings = settings
        self.last_retrieval: dict[str, Any] = {}
        self._qdrant = None
        self.upload_dir = resolve_app_paths(create=True).documents
        path = Path(settings.sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL,
                checksum TEXT NOT NULL, embedding_model TEXT NOT NULL,
                created_at TEXT NOT NULL, chunk_count INTEGER NOT NULL,
                file_type TEXT NOT NULL, document_type TEXT NOT NULL,
                scope TEXT NOT NULL CHECK(scope IN ('main', 'reference')),
                UNIQUE(name, scope)
            );
            CREATE TABLE IF NOT EXISTS chunks (
                document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
                page INTEGER NOT NULL, content TEXT NOT NULL,
                vector_json TEXT NOT NULL,
                PRIMARY KEY(document_id, ordinal),
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS document_types (
                name TEXT PRIMARY KEY COLLATE NOCASE,
                created_at TEXT NOT NULL
            );
        """)
        self.connection.commit()

        # Upgrade previous releases in place without losing stored chunks, IDs,
        # or original uploads. Old versions had UNIQUE(name), with no scopes.
        self._migrate_documents()
        self._ensure_index_metadata_schema()
        self._ensure_two_stage_schema()
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO document_types(name, created_at) VALUES (?,?)",
                [(name, datetime.now(UTC).isoformat()) for name in DEFAULT_DOCUMENT_TYPES],
            )
            self.connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_scope_type "
                "ON documents(scope, document_type)"
            )

    def _migrate_documents(self) -> None:
        cols = {row["name"] for row in self.connection.execute("PRAGMA table_info(documents)")}
        schema = self.connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='documents'"
        ).fetchone()[0]
        if {"file_type", "document_type", "scope"}.issubset(cols) and "UNIQUE(name, scope)" in schema:
            return
        rows = [dict(row) for row in self.connection.execute("SELECT * FROM documents")]
        self.connection.commit()
        self.connection.execute("PRAGMA foreign_keys=OFF")
        try:
            with self.connection:
                self.connection.execute("""
                    CREATE TABLE documents_migrated (
                        id TEXT PRIMARY KEY, name TEXT NOT NULL,
                        checksum TEXT NOT NULL, embedding_model TEXT NOT NULL,
                        created_at TEXT NOT NULL, chunk_count INTEGER NOT NULL,
                        file_type TEXT NOT NULL, document_type TEXT NOT NULL,
                        scope TEXT NOT NULL CHECK(scope IN ('main', 'reference')),
                        UNIQUE(name, scope)
                    )
                """)
                for row in rows:
                    self.connection.execute("""
                        INSERT INTO documents_migrated
                        (id,name,checksum,embedding_model,created_at,chunk_count,
                         file_type,document_type,scope) VALUES (?,?,?,?,?,?,?,?,?)
                    """, (row["id"], row["name"], row["checksum"],
                          row["embedding_model"], row["created_at"], row["chunk_count"],
                          row.get("file_type") or Path(row["name"]).suffix.lower().lstrip("."),
                          row.get("document_type") or "Reference Document",
                          row.get("scope") or "main"))
                self.connection.execute("DROP TABLE documents")
                self.connection.execute("ALTER TABLE documents_migrated RENAME TO documents")
        finally:
            self.connection.execute("PRAGMA foreign_keys=ON")

    def _ensure_index_metadata_schema(self) -> None:
        """Upgrade existing SQLite indexes without re-embedding stored documents.

        A child row records the physical vector implementation and summary.
        Foreign keys enforce cascading deletion from the document root.
        """
        with self.connection:
            self.connection.execute("""
                CREATE TABLE IF NOT EXISTS document_index_metadata (
                    document_id TEXT PRIMARY KEY,
                    vector_storage_backend TEXT NOT NULL,
                    vector_storage_library TEXT NOT NULL,
                    vector_search_library TEXT NOT NULL,
                    vector_type TEXT NOT NULL,
                    distance_metric TEXT NOT NULL,
                    vector_dimensions INTEGER NOT NULL CHECK(vector_dimensions >= 0),
                    file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes >= 0),
                    indexed_at TEXT NOT NULL,
                    summary_text TEXT NOT NULL DEFAULT '',
                    summary_method TEXT NOT NULL,
                    summary_model TEXT,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                )
            """)
            # Older indexes had documents/chunks only. Backfill metadata and
            # preserve every original embedding, document ID and classification.
            old = self.connection.execute("""
                SELECT d.id, d.name, d.created_at
                FROM documents d
                LEFT JOIN document_index_metadata m ON m.document_id=d.id
                WHERE m.document_id IS NULL
            """).fetchall()
            for row in old:
                snippets = self.connection.execute(
                    "SELECT content, vector_json FROM chunks WHERE document_id=? "
                    "ORDER BY ordinal LIMIT 8", (row["id"],),
                ).fetchall()
                dimensions = 0
                if snippets:
                    try:
                        dimensions = len(json.loads(snippets[0]["vector_json"]))
                    except (TypeError, ValueError):
                        dimensions = 0
                original = self._raw_path(row["id"], row["name"])
                file_size = original.stat().st_size if original.is_file() else 0
                self.connection.execute("""
                    INSERT INTO document_index_metadata
                    (document_id, vector_storage_backend, vector_storage_library,
                     vector_search_library, vector_type, distance_metric,
                     vector_dimensions, file_size_bytes, indexed_at,
                     summary_text, summary_method, summary_model)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (row["id"], VECTOR_STORAGE_BACKEND, VECTOR_STORAGE_LIBRARY,
                      VECTOR_SEARCH_LIBRARY, VECTOR_TYPE, VECTOR_DISTANCE_METRIC,
                      dimensions, file_size, row["created_at"],
                      extractive_document_summary([r["content"] for r in snippets]),
                      "legacy_extractive", None))

    def _ensure_two_stage_schema(self) -> None:
        """One vector per document in SQLite; second-stage vectors are separate.

        Existing passage vectors are retained. Legacy summaries are embedded
        lazily on the first query; migration never calls a hosted model.
        """
        with self.connection:
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS summary_embeddings (
                    document_id TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    dimension INTEGER NOT NULL CHECK(dimension > 0),
                    vector_json TEXT NOT NULL,
                    indexed_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS fulltext_index_state (
                    document_id TEXT PRIMARY KEY,
                    backend TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    collection_name TEXT,
                    status TEXT NOT NULL CHECK(status IN ('pending','ready')),
                    indexed_at TEXT,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
            """)
            self.connection.execute("""
                INSERT OR IGNORE INTO fulltext_index_state
                    (document_id, backend, embedding_model, collection_name, status)
                SELECT id, ?, embedding_model, NULL, 'pending' FROM documents
            """, (self.settings.full_text_backend,))

    def _qdrant_store(self):
        if self._qdrant is None:
            from stratflow.processor.fulltext_vectors import QdrantPassageStore
            self._qdrant = QdrantPassageStore(self.settings)
        return self._qdrant

    @staticmethod
    def _validate_vectors(vectors: Any, expected: int) -> np.ndarray:
        array = np.asarray(vectors, dtype=float)
        if (array.ndim != 2 or array.shape[0] != expected or array.shape[1] < 1
                or not np.isfinite(array).all()):
            raise ValueError("Embedding provider returned invalid or mismatched vectors")
        return array

    def _ensure_summaries(self, documents: list[sqlite3.Row],
                          embeddings: EmbeddingClient, embedding_model: str) -> None:
        """Lazy one-vector migration for pre-existing documents, no passage re-embedding."""
        missing = [row for row in documents if row["summary_model_embedding"] != embedding_model]
        if not missing:
            return
        vectors = self._validate_vectors(embeddings.embed_documents(
            [row["summary_text"] for row in missing]), len(missing))
        with self.connection:
            self.connection.executemany("""
                INSERT INTO summary_embeddings
                    (document_id, embedding_model, dimension, vector_json, indexed_at)
                VALUES (?,?,?,?,?)
                ON CONFLICT(document_id) DO UPDATE SET
                    embedding_model=excluded.embedding_model,
                    dimension=excluded.dimension, vector_json=excluded.vector_json,
                    indexed_at=excluded.indexed_at
            """, [(row["id"], embedding_model, vectors.shape[1],
                    json.dumps(vector.tolist()), datetime.now(UTC).isoformat())
                    for row, vector in zip(missing, vectors)])

    def _eligible_documents(self, *, embedding_model: str,
                            document_ids: list[str] | None,
                            document_types: list[str] | None,
                            scope: str) -> list[sqlite3.Row]:
        rows = list(self.connection.execute("""
            SELECT d.id, d.name, d.scope, d.document_type, d.embedding_model,
                   m.summary_text, s.vector_json AS summary_vector,
                   s.embedding_model AS summary_model_embedding
            FROM documents d
            JOIN document_index_metadata m ON m.document_id=d.id
            LEFT JOIN summary_embeddings s ON s.document_id=d.id
            WHERE d.embedding_model=? AND d.scope=? ORDER BY d.name
        """, (embedding_model, scope)))
        if document_ids is not None:
            allowed = set(document_ids)
            rows = [row for row in rows if row["id"] in allowed]
        if document_types is not None:
            allowed_types = set(document_types)
            rows = [row for row in rows if row["document_type"] in allowed_types]
        return rows

    def search_document_summaries(self, query: str, embeddings: EmbeddingClient,
                                  *, embedding_model: str, k: int = 5,
                                  document_ids: list[str] | None = None,
                                  document_types: list[str] | None = None,
                                  scope: str = "main",
                                  query_vector: np.ndarray | None = None) -> list[dict[str, Any]]:
        self._validate_scope(scope)
        if k < 1:
            raise ValueError("k must be >=1")
        rows = self._eligible_documents(
            embedding_model=embedding_model, document_ids=document_ids,
            document_types=document_types, scope=scope)
        if not rows:
            return []
        self._ensure_summaries(rows, embeddings, embedding_model)
        rows = self._eligible_documents(
            embedding_model=embedding_model, document_ids=document_ids,
            document_types=document_types, scope=scope)
        vectors = self._validate_vectors(
            [json.loads(row["summary_vector"]) for row in rows], len(rows))
        query_vector = np.asarray(
            embeddings.embed_query(query) if query_vector is None else query_vector,
            dtype=float,
        )
        if query_vector.shape != (vectors.shape[1],) or not np.isfinite(query_vector).all():
            raise ValueError("Summary embedding dimension mismatch; re-index summaries")
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
        scores = np.divide(vectors @ query_vector, norms,
                           out=np.zeros(len(rows)), where=norms > 0)
        ranks = np.argsort(-scores, kind="stable")[:k]
        return [{"id": rows[i]["id"], "name": rows[i]["name"],
                 "document_type": rows[i]["document_type"],
                 "summary": rows[i]["summary_text"], "similarity": float(scores[i])}
                for i in ranks]

    def _prepare_fulltext(self, document_ids: list[str], embeddings: EmbeddingClient,
                          embedding_model: str) -> None:
        """Embed the passages only for selected documents and only once per model."""
        for document_id in document_ids:
            existing = self.connection.execute("""
                SELECT * FROM fulltext_index_state WHERE document_id=?
            """, (document_id,)).fetchone()
            if (existing and existing["status"] == "ready" and
                    existing["embedding_model"] == embedding_model and
                    existing["backend"] == self.settings.full_text_backend):
                continue
            chunks = [dict(row) for row in self.connection.execute("""
                SELECT ordinal, page, content, vector_json FROM chunks
                WHERE document_id=? ORDER BY ordinal
            """, (document_id,))]
            if not chunks:
                continue
            # Legacy vectors are preserved and reused if they match the model.
            legacy = (existing and existing["embedding_model"] == embedding_model
                      and all(row["vector_json"] for row in chunks))
            try:
                vectors = self._validate_vectors(
                    [json.loads(row["vector_json"]) for row in chunks]
                    if legacy else embeddings.embed_documents(
                        [row["content"] for row in chunks]), len(chunks))
            except (ValueError, TypeError):
                vectors = self._validate_vectors(embeddings.embed_documents(
                    [row["content"] for row in chunks]), len(chunks))
            collection = None
            if existing and existing["backend"] == "qdrant" and existing["collection_name"]:
                # Prevent remote/orphaned vectors when a provider is changed.
                self._qdrant_store().delete_document(existing["collection_name"], document_id)
            if self.settings.full_text_backend == "qdrant":
                qdrant = self._qdrant_store()
                collection = qdrant.collection(embedding_model, int(vectors.shape[1]))
                qdrant.upsert_document(collection, document_id, chunks, vectors)
            with self.connection:
                if self.settings.full_text_backend == "sqlite":
                    self.connection.executemany("""
                        UPDATE chunks SET vector_json=? WHERE document_id=? AND ordinal=?
                    """, [(json.dumps(vector.tolist()), document_id, row["ordinal"])
                          for row, vector in zip(chunks, vectors)])
                self.connection.execute("""
                    INSERT INTO fulltext_index_state
                        (document_id, backend, embedding_model, collection_name, status, indexed_at)
                    VALUES (?,?,?,?,'ready',?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        backend=excluded.backend, embedding_model=excluded.embedding_model,
                        collection_name=excluded.collection_name, status=excluded.status,
                        indexed_at=excluded.indexed_at
                """, (document_id, self.settings.full_text_backend,
                      embedding_model, collection, datetime.now(UTC).isoformat()))

    @staticmethod
    def _validate_summary(summary: str) -> str:
        text = summary.strip()
        if not text or len(text) > 10000:
            raise ValueError("Document summary must be 1-10000 characters")
        return text

    @staticmethod
    def _validate_scope(scope: str) -> str:
        if scope not in DOCUMENT_SCOPES:
            raise ValueError(f"Document scope must be one of {DOCUMENT_SCOPES}")
        return scope

    def list_document_types(self) -> list[str]:
        return [row["name"] for row in self.connection.execute(
            "SELECT name FROM document_types ORDER BY name COLLATE NOCASE"
        )]

    def add_document_type(self, name: str) -> str:
        name = name.strip()
        if not 1 <= len(name) <= 80 or any(ord(char) < 32 for char in name):
            raise ValueError("Document type must be 1-80 printable characters")
        with self.connection:
            self.connection.execute(
                "INSERT INTO document_types(name,created_at) VALUES (?,?)",
                (name, datetime.now(UTC).isoformat()),
            )
        return name

    def delete_document_type(self, name: str) -> bool:
        if name in DEFAULT_DOCUMENT_TYPES:
            raise ValueError("Built-in document types cannot be removed")
        if self.connection.execute(
            "SELECT 1 FROM documents WHERE document_type=? COLLATE NOCASE LIMIT 1", (name,),
        ).fetchone():
            raise ValueError("Document type is in use; reclassify its documents first")
        with self.connection:
            deleted = self.connection.execute(
                "DELETE FROM document_types WHERE name=? COLLATE NOCASE", (name,),
            )
        return deleted.rowcount > 0

    def set_document_type(self, document_ids: list[str], document_type: str) -> int:
        category = self.connection.execute(
            "SELECT name FROM document_types WHERE name=? COLLATE NOCASE",
            (document_type,),
        ).fetchone()
        if not category:
            raise ValueError("Unknown document type; create it before assigning")
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        rows = self.connection.execute(
            f"SELECT id,scope FROM documents WHERE id IN ({placeholders})", ids,
        ).fetchall()
        if len(rows) != len(ids):
            raise ValueError("Selection contains an unknown document ID")
        if any(row["scope"] != "main" for row in rows):
            raise ValueError("Comparison documents must remain Reference Document")
        with self.connection:
            result = self.connection.execute(
                f"UPDATE documents SET document_type=? WHERE id IN ({placeholders})",
                [category["name"], *ids],
            )
        return result.rowcount

    def ingest(self, name: str, raw: bytes, embeddings: EmbeddingClient,
               *, embedding_model: str, document_type: str | None = None,
               scope: str = "main", force: bool = False,
               summary_text: str | None = None,
               summary_model: str | None = None) -> dict[str, Any]:
        self._validate_scope(scope)
        safe_name = Path(name.replace("\\", "/")).name
        if not safe_name or safe_name in {".", ".."} or "\x00" in safe_name or len(safe_name) > 200:
            raise ValueError("Document filename is required")
        if summary_text is not None:
            summary_text = self._validate_summary(summary_text)
        if summary_model and summary_text is None:
            raise ValueError("summary_model requires summary_text")
        digest = hashlib.sha256(raw).hexdigest()
        existing = self.connection.execute(
            "SELECT * FROM documents WHERE name=? AND scope=?", (safe_name, scope),
        ).fetchone()
        category = ("Reference Document" if scope == "reference" else
                    document_type or (existing["document_type"] if existing else "Reference Document"))
        stored = self.connection.execute(
            "SELECT name FROM document_types WHERE name=? COLLATE NOCASE", (category,),
        ).fetchone()
        if not stored:
            raise ValueError(f"Unknown document type: {category}. Add the type first")
        category = stored["name"]
        if (existing and existing["checksum"] == digest
                and existing["embedding_model"] == embedding_model and not force):
            if summary_text is not None:
                self.update_document_summary(existing["id"], summary_text,
                                             summary_model=summary_model)
            if existing["document_type"] != category:
                with self.connection:
                    self.connection.execute(
                        "UPDATE documents SET document_type=? WHERE id=?",
                        (category, existing["id"]),
                    )
                return {"id": existing["id"], "name": safe_name,
                        "chunks": existing["chunk_count"], "status": "recategorized",
                        "document_type": category, "scope": scope}
            return {"id": existing["id"], "name": safe_name,
                    "chunks": existing["chunk_count"],
                    "status": "summary_updated" if summary_text is not None else "unchanged",
                    "document_type": category, "scope": scope}
        parts = extract_document(safe_name, raw, max_upload_mb=self.settings.max_upload_mb)
        chunks = [(part.page, passage)
                  for part in parts
                  for passage in split_document_text(
                      part.text, self.settings.chunk_size, self.settings.chunk_overlap,
                  )]
        if not chunks:
            raise ValueError("No extractable document text (scanned PDF may need OCR)")
        if len(chunks) > self.settings.max_chunks_per_document:
            raise ValueError("Document has too many text chunks; split it before indexing")
        prior_metadata = (self.get_document_metadata(existing["id"]) if existing else None)
        if summary_text is None and existing and existing["checksum"] == digest and prior_metadata \
                and prior_metadata["summary_method"] in {"manual", "provided", "llm"}:
            # Do not discard a human-approved/LLM-produced synopsis on re-index.
            summary_text = prior_metadata["summary_text"]
            method = prior_metadata["summary_method"]
            summary_model = prior_metadata["summary_model"]
        elif summary_text is not None:
            method = "llm" if summary_model else "provided"
        else:
            summary_text = extractive_document_summary([text for _, text in chunks])
            method = "extractive"
            summary_model = None
        # Only the summary is embedded at ingestion; text passages remain unembedded
        # until a second-stage retrieval selects the document.
        summary_vector = self._validate_vectors(
            embeddings.embed_documents([summary_text]), 1)[0]
        if existing:
            old_state = self.connection.execute(
                "SELECT backend,collection_name FROM fulltext_index_state WHERE document_id=?",
                (existing["id"],)).fetchone()
            if old_state and old_state["backend"] == "qdrant" and old_state["collection_name"]:
                self._qdrant_store().delete_document(old_state["collection_name"], existing["id"])
        identifier = (existing["id"] if existing else hashlib.sha256(
            (scope + "\x00" + safe_name + digest).encode()).hexdigest()[:32])
        with self.connection:
            self.connection.execute("DELETE FROM documents WHERE name=? AND scope=?",
                                    (safe_name, scope))
            self.connection.execute(
                """INSERT INTO documents
                   (id,name,checksum,embedding_model,created_at,chunk_count,
                    file_type,document_type,scope) VALUES (?,?,?,?,?,?,?,?,?)""",
                (identifier, safe_name, digest, embedding_model,
                 datetime.now(UTC).isoformat(), len(chunks),
                 Path(safe_name).suffix.lower().lstrip("."), category, scope),
            )
            self.connection.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?)",
                [(identifier, n, page, text, "")
                 for n, (page, text) in enumerate(chunks, start=1)],
            )
            self.connection.execute("""
                INSERT INTO document_index_metadata
                (document_id, vector_storage_backend, vector_storage_library,
                 vector_search_library, vector_type, distance_metric,
                 vector_dimensions, file_size_bytes, indexed_at,
                 summary_text, summary_method, summary_model)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """, (identifier, VECTOR_STORAGE_BACKEND, VECTOR_STORAGE_LIBRARY,
                  VECTOR_SEARCH_LIBRARY, VECTOR_TYPE, VECTOR_DISTANCE_METRIC,
                  int(len(summary_vector)), len(raw), datetime.now(UTC).isoformat(),
                  summary_text, method, summary_model))
            self.connection.execute("""
                INSERT INTO summary_embeddings
                  (document_id,embedding_model,dimension,vector_json,indexed_at)
                VALUES (?,?,?,?,?)
            """, (identifier, embedding_model, int(len(summary_vector)),
                  json.dumps(summary_vector.tolist()), datetime.now(UTC).isoformat()))
            self.connection.execute("""
                INSERT INTO fulltext_index_state
                  (document_id,backend,embedding_model,collection_name,status,indexed_at)
                VALUES (?,?,?,?,?,NULL)
            """, (identifier, self.settings.full_text_backend, embedding_model,
                  None, "pending"))
        # The original stays available for audit and re-embedding with a new model.
        self._raw_path(identifier, safe_name).write_bytes(raw)
        return {"id": identifier, "name": safe_name, "chunks": len(chunks),
                "status": "updated" if existing else "indexed",
                "document_type": category, "scope": scope,
                "indexed_at": self.get_document_metadata(identifier)["indexed_at"],
                "file_size_bytes": len(raw), "summary_method": method}

    def reindex_documents(self, document_ids: list[str], embeddings: EmbeddingClient,
                          *, embedding_model: str) -> list[dict[str, Any]]:
        results = []
        for document_id in dict.fromkeys(document_ids):
            row = self.connection.execute(
                "SELECT * FROM documents WHERE id=?", (document_id,),
            ).fetchone()
            if row is None:
                results.append({"id": document_id, "status": "failed",
                                "error": "Document no longer exists"})
                continue
            original = self.original_path(document_id)
            if original is None or not original.is_file():
                results.append({"id": document_id, "name": row["name"],
                                "status": "failed", "error": "Original upload unavailable"})
                continue
            try:
                results.append(self.ingest(
                    row["name"], original.read_bytes(), embeddings,
                    embedding_model=embedding_model, document_type=row["document_type"],
                    scope=row["scope"], force=True,
                ))
            except (ValueError, OSError, RuntimeError) as exc:
                results.append({"id": document_id, "name": row["name"],
                                "status": "failed", "error": str(exc)})
        return results

    def _raw_path(self, identifier: str, name: str) -> Path:
        return self.upload_dir / f"{identifier}_{name}"

    def original_path(self, document_id: str) -> Path | None:
        row = self.connection.execute(
            "SELECT name FROM documents WHERE id=?", (document_id,),
        ).fetchone()
        return self._raw_path(document_id, row["name"]) if row else None

    def search(self, query: str, embeddings: EmbeddingClient, *, embedding_model: str,
               k: int = 5, document_ids: list[str] | None = None,
               document_types: list[str] | None = None,
               scope: str = "main", full_scan: bool | None = None) -> list[SourceHit]:
        """Two-stage document RAG (or an explicit full-corpus bypass).

        1) SQLite/NumPy cosine similarity among one summary vector per document.
        2) On-demand full-text embedding/search in the selected vector backend.
        """
        self._validate_scope(scope)
        if k < 1:
            raise ValueError("k must be >=1")
        if full_scan is None:
            full_scan = self.settings.retrieval_mode == "full_scan"
        eligible = self._eligible_documents(
            embedding_model=embedding_model, document_ids=document_ids,
            document_types=document_types, scope=scope)
        if not eligible:
            self.last_retrieval = {"mode": "full_scan" if full_scan else "summary_first",
                                   "eligible": 0, "shortlisted": 0}
            return []
        query_vector = np.asarray(embeddings.embed_query(query), dtype=float)
        if query_vector.ndim != 1 or not np.isfinite(query_vector).all():
            raise ValueError("Invalid query embedding")
        if full_scan:
            selected = [row["id"] for row in eligible]
            summaries = []
        else:
            summaries = self.search_document_summaries(
                query, embeddings, embedding_model=embedding_model,
                k=self.settings.summary_top_n, document_ids=document_ids,
                document_types=document_types, scope=scope,
                query_vector=query_vector,
            )
            selected = [row["id"] for row in summaries]
        self.last_retrieval = {
            "mode": "full_scan" if full_scan else "summary_first",
            "eligible": len(eligible), "shortlisted": len(selected),
            "summary_matches": summaries, "full_text_backend": self.settings.full_text_backend,
        }
        if not selected:
            return []
        self._prepare_fulltext(selected, embeddings, embedding_model)
        placeholders = ",".join("?" for _ in selected)
        docrows = self.connection.execute(
            f"SELECT id,name,scope,document_type FROM documents WHERE id IN ({placeholders})",
            selected).fetchall()
        lookup = {row["id"]: row for row in docrows}
        if self.settings.full_text_backend == "qdrant":
            states = list(self.connection.execute(
                f"SELECT DISTINCT collection_name FROM fulltext_index_state "
                f"WHERE document_id IN ({placeholders}) AND status='ready'",
                selected))
            matching = []
            for state in states:
                matching.extend(self._qdrant_store().search(
                    state["collection_name"], query_vector, selected, k))
            matching.sort(key=lambda r: r["similarity"], reverse=True)
            return [SourceHit(row["document_id"], lookup[row["document_id"]]["name"],
                              row["page"], row["ordinal"], row["content"],
                              row["similarity"], scope,
                              lookup[row["document_id"]]["document_type"])
                    for row in matching[:k] if row["document_id"] in lookup]
        chunks = list(self.connection.execute(f"""
            SELECT d.id, d.name, d.scope, d.document_type,
                   c.ordinal, c.page, c.content, c.vector_json
            FROM chunks c JOIN documents d ON c.document_id=d.id
            WHERE d.id IN ({placeholders}) ORDER BY d.name,c.ordinal
        """, selected))
        if not chunks:
            return []
        vectors = self._validate_vectors(
            [json.loads(row["vector_json"]) for row in chunks], len(chunks))
        if query_vector.shape != (vectors.shape[1],):
            raise ValueError("Embedding dimension changed; reindex document passages")
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
        scores = np.divide(vectors @ query_vector, norms,
                           out=np.zeros(len(chunks)), where=norms > 0)
        ranks = np.argsort(-scores, kind="stable")[:k]
        return [SourceHit(chunks[i]["id"], chunks[i]["name"], chunks[i]["page"],
                          chunks[i]["ordinal"], chunks[i]["content"],
                          float(scores[i]), chunks[i]["scope"],
                          chunks[i]["document_type"]) for i in ranks]

    def get_document_metadata(self, document_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("""
            SELECT d.*, m.vector_storage_backend, m.vector_storage_library,
                   m.vector_search_library, m.vector_type, m.distance_metric,
                   m.vector_dimensions, m.file_size_bytes, m.indexed_at,
                   m.summary_text, m.summary_method, m.summary_model,
                   COALESCE(f.status, 'pending') AS full_text_status,
                   f.backend AS full_text_backend, f.collection_name AS full_text_collection,
                   f.indexed_at AS full_text_indexed_at,
                   s.embedding_model AS summary_embedding_model,
                   s.dimension AS summary_embedding_dimensions,
                   s.indexed_at AS summary_indexed_at
            FROM documents d JOIN document_index_metadata m ON m.document_id=d.id
            LEFT JOIN fulltext_index_state f ON f.document_id=d.id
            LEFT JOIN summary_embeddings s ON s.document_id=d.id
            WHERE d.id=?
        """, (document_id,)).fetchone()
        return dict(row) if row else None

    def update_document_summary(self, document_id: str, summary_text: str,
                                *, summary_model: str | None = None) -> bool:
        summary = self._validate_summary(summary_text)
        with self.connection:
            updated = self.connection.execute("""
                UPDATE document_index_metadata
                SET summary_text=?, summary_method=?, summary_model=?
                WHERE document_id=?
            """, (summary, "llm" if summary_model else "manual",
                  summary_model, document_id))
            if updated.rowcount:
                self.connection.execute(
                    "DELETE FROM summary_embeddings WHERE document_id=?", (document_id,))
        return updated.rowcount > 0

    def list_documents(self, *, scope: str | None = None,
                       document_types: list[str] | None = None) -> list[dict[str, Any]]:
        if scope is not None:
            self._validate_scope(scope)
        rows = self.connection.execute("""
            SELECT d.*, m.vector_storage_backend, m.vector_storage_library,
                   m.vector_search_library, m.vector_type, m.distance_metric,
                   m.vector_dimensions, m.file_size_bytes, m.indexed_at,
                   m.summary_text, m.summary_method, m.summary_model,
                   COALESCE(f.status, 'pending') AS full_text_status,
                   f.backend AS full_text_backend, f.collection_name AS full_text_collection,
                   f.indexed_at AS full_text_indexed_at,
                   s.embedding_model AS summary_embedding_model,
                   s.dimension AS summary_embedding_dimensions,
                   s.indexed_at AS summary_indexed_at
            FROM documents d
            JOIN document_index_metadata m ON m.document_id=d.id
            LEFT JOIN fulltext_index_state f ON f.document_id=d.id
            LEFT JOIN summary_embeddings s ON s.document_id=d.id
            ORDER BY m.indexed_at DESC, d.name
        """)
        rows = rows.fetchall()
        if scope is not None:
            rows = [row for row in rows if row["scope"] == scope]
        if document_types is not None:
            rows = [row for row in rows if row["document_type"] in set(document_types)]
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        path = self.original_path(document_id)
        stored = self.connection.execute(
            "SELECT backend,collection_name FROM fulltext_index_state WHERE document_id=?",
            (document_id,),).fetchone()
        if stored and stored["backend"] == "qdrant" and stored["collection_name"]:
            self._qdrant_store().delete_document(stored["collection_name"], document_id)
        with self.connection:
            result = self.connection.execute("DELETE FROM documents WHERE id=?", (document_id,))
        if result.rowcount and path and path.is_file():
            path.unlink()
        return result.rowcount > 0

    def close(self) -> None:
        self.connection.close()
        if self._qdrant is not None:
            self._qdrant.close()

    def __enter__(self) -> "SQLiteDocumentIndex":  # noqa: PYI034 -- Python 3.11 typing
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def create_document_index(settings: RAGSettings) -> DocumentIndex:
    return SQLiteDocumentIndex(settings)
