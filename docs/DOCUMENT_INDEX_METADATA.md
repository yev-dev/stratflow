# Data Insights: persisted document-index metadata

The document index stores source metadata, passage text and **one summary embedding per document** in SQLite. Stage 1 uses NumPy cosine similarity; stage 2 embeds selected document passages on demand into the configured SQLite or Qdrant backend. See [TWO_STAGE_DOCUMENT_RAG.md](TWO_STAGE_DOCUMENT_RAG.md).

## Database schema and referential integrity

SQLite uses five related tables:

```text
  documents (id PK, name, document_type, scope, file_type,
             checksum, embedding_model, created_at, chunk_count)
         │
         ├── chunks (document_id FK → documents.id ON DELETE CASCADE,
         │           ordinal, page, content, vector_json)
         │
         ├── document_index_metadata (document_id PK/FK ON DELETE CASCADE,
         │      summary_text, file_size_bytes, timestamps, model details)
         ├── summary_embeddings (document_id PK/FK ON DELETE CASCADE,
         │      embedding_model, vector_json, dimension, indexed_at)
         └── fulltext_index_state (document_id PK/FK ON DELETE CASCADE,
                backend, embedding_model, collection_name, status, indexed_at)
```

The `documents` table is the parent. Every metadata row and every chunk references its document via a SQLite foreign key. Each connection enables `PRAGMA foreign_keys=ON`. Deleting a document through `DocumentIndex.delete_document(id)` removes its document row, **all stored chunk texts/vectors**, **all associated metadata**, and its archived source upload from the local documents folder. Other documents and their metadata are unaffected. The `DocumentIndex.list_documents()` API includes joined metadata for the dashboard; `get_document_metadata(id)` returns one complete record.

### Field meanings

| Field | Meaning |
|---|---|
| `name`, `file_type`, `document_type`, `scope` | Source filename, PDF/DOCX/CSV/etc., user-defined category, main or reference index |
| `embedding_model` | Model ID for summary and on-demand passage embeddings |
| `chunk_count` | Number of extracted passages (not necessarily embedded yet) |
| `indexed_at` | UTC timestamp of the latest successful indexing or re-indexing |
| `file_size_bytes` | Size of the original uploaded bytes; not the estimated token count |
| `vector_storage_backend` | Legacy catalogue storage descriptor; see `full_text_backend` for actual passage store |
| `vector_storage_library` | Python `sqlite3` module |
| `vector_search_library` | NumPy; brute-force cosine search |
| `vector_type` / `distance_metric` | `dense` / `cosine` |
| `vector_dimensions` | Dimensionality of the generated embedding vectors |
| `summary_text` | Persisted document synopsis for maintenance and later processing |
| `summary_method` | `extractive`, `legacy_extractive`, `manual`, `provided` or `llm` |
| `summary_model` | Model name if an LLM-produced summary was explicitly supplied |

## Indexing and summaries

`ingest()` parses and splits the document, embeds **only its summary**, and stores unembedded passages and metadata in SQLite. Passage embeddings are created when a search selects that document. The default summary is a short **offline extractive synopsis** from the source text: it incurs no extra LLM requests and must not be mistaken for an LLM-generated analytical summary. It can be reviewed/edited in **Data Insights → Documents → Index metadata and document summary**. User-entered summaries and explicitly provided LLM summaries are preserved when the same source is re-embedded with a new model. If the source content changes, the summary is regenerated to avoid stale claims.

To supply an externally generated summary (for example from a configured LiteLLM summarisation stage):

```python
with create_document_index(config.rag) as index:
    record = index.ingest(
        "risk_view.pdf", pdf_bytes, embedding_client,
        embedding_model="ollama/nomic-embed-text",
        document_type="Market Risk View",
        summary_text="Risk view: inflation sensitivity increases under high rates.",
        summary_model="deepseek/deepseek-chat",
    )
    print(index.get_document_metadata(record["id"]))
```

No LLM summary is created unless a caller explicitly supplies one. The indexer must not insert undocumented model names into `summary_model`.

For a human-reviewed synopsis, call `index.update_document_summary(document_id, summary_text)`. The previous summary embedding is invalidated and one new summary vector is generated at the next query; passage embeddings are unchanged.

## Re-indexing, deletion, and migrations

- **Re-index**: Re-extracts the archived source and calls the selected embedding model, then replaces the passages, summary embedding and metadata for that document; the full-text index becomes `pending`. When the model changes, new searches use only embeddings of the selected model. Failures during extraction or embedding leave the previous index intact.
- **Delete**: Uses `ON DELETE CASCADE` for all four child tables. When Qdrant was used, external points are deleted before the SQLite parent row. The local archived source file is removed after the SQL commit.
- **Migration**: Opening a database created by an older version automatically creates `document_index_metadata` and backfills existing records *without requesting new embeddings*. Existing vectors, document identifiers, categories, and scopes are preserved. If the old archive was unavailable, `file_size_bytes=0` means *unknown for migrated records*, not that the original upload was empty. `summary_method=legacy_extractive` identifies migrated summaries. Opening again does not duplicate metadata.
- **Integrity check**: In Jupyter or SQLite, run `PRAGMA foreign_key_check;` (should return no rows). Also verify deletion via `SELECT * FROM document_index_metadata WHERE document_id=?;` and `SELECT * FROM chunks WHERE document_id=?;`.

**External backend note:** Qdrant is now an optional second-stage store. Foreign keys cannot remove external points; the service deletes them separately before SQL removal. Production deployment needs an outbox or reconciliation job to recover from crashes between stores.
