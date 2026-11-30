# Data Insights — two-stage document RAG

This document describes the **actual implemented** document retrieval pipeline in
`stratflow` v0.11.7, not the numeric time-series anomaly RAG pipeline.

## Why two stages?

It is expensive and unnecessary to embed every page of every research document
at upload time when most questions concern a small subset of files.

**Stage 1: document discovery**

1. Parse each PDF/DOCX/CSV/Markdown/TXT upload and save its extracted passage
   text in `~/stratflow/data/insights.sqlite3` (source bytes remain archived).
2. Build an *extractive* summary from the document, or use an explicitly
   provided human/LLM summary.
3. Call LiteLLM embeddings for **only this summary**: exactly one vector per
   newly indexed document. Save it in the `summary_embeddings` SQLite table.
4. For a user question, embed its text and calculate cosine similarity across
   the eligible document summaries using NumPy.
5. Select up to `rag.summary_top_n` relevant document IDs.

**Stage 2: passage retrieval**

1. For each shortlisted document, check `fulltext_index_state` in SQLite.
2. If the passages have not been embedded with the selected embedding model and
   backend, generate their embeddings **on demand** (only shortlisted files).
3. Store or query those embeddings in the selected `rag.full_text_backend`:
   - `sqlite`: vectors in `chunks.vector_json`, NumPy cosine similarity.
   - `qdrant`: persistent Qdrant collection selected by model + dimension.
     Choose a local `qdrant_path` or a remote `qdrant_url`.
4. Return the highest-scoring cited passages, and only then send relevant
   excerpts to the language model through the existing tool/processor boundary.

**Full-scan override:** Set `rag.retrieval_mode: full_scan`, tick **Full scan
first (search all eligible documents)** in Data Insights, or pass
`stratflow --full-document-scan --ask "..."`. This bypasses *summary-based
shortlisting*; it does not bypass passage retrieval, model authentication,
context-window limits, or provider quotas. The first such search can trigger
embedding every eligible file and consume substantially more time/tokens.

```
                   SQLite document catalogue
File upload -----> summary + one embedding per document
                            |
User question --------> NumPy cosine search
                            |
                 top N candidate document IDs
                            |
           +----------------+-----------------+
           |                                  |
      on-demand full text                full-scan override
      for shortlisted IDs                all eligible IDs
           |                                  |
           +-----------configured------------+
                   passage vector store
                 (SQLite or Qdrant)
                            |
                      top K passages
                            |
                  LangGraph / LiteLLM answer
```

## Configuration

```yaml
# config/base.yaml (each profile can override these keys)
rag:
  sqlite_path: data/insights.sqlite3
  retrieval_mode: summary_first   # full_scan is also supported
  summary_top_n: 5
  top_k: 5                        # final passage count, not document count
  full_text_backend: sqlite       # or qdrant
  qdrant_url: null                # null -> local persistent Qdrant path
  qdrant_path: data/qdrant_documents
  qdrant_collection_prefix: stratflow_document_passages
```

Example override in `config/prod.yaml`:

```yaml
rag:
  summary_top_n: 8
  full_text_backend: qdrant
  qdrant_url: https://YOUR-QDRANT-HOST.example
```

Never store real Qdrant credentials in YAML. Provide credentials from a secured
source and create `RAGSettings(qdrant_api_key=...)` at runtime. Hosted LLM and
embedding calls still use the shared LiteLLM credential factory. Both summary
and passage embedding stages use the *same selected embedding model*; model
changes require re-indexing source documents.

## Comparison document workflow

Reference documents remain in a separate `scope=reference` catalogue.
The comparison tool first retrieves passages from the selected reference
and then searches the filtered `scope=main` documents using the same two stages.
A reference is not added to the main collection, and scopes and document-type
filters are applied *before* the summary similarity ranking.

## Persistence, migration and deletion

- `documents`: source metadata, classification, checksum and scope.
- `document_index_metadata`: summary text, method, timestamps and file size.
- `summary_embeddings`: **one vector per document**, model and timestamp.
- `chunks`: original extracted passage text and (only when SQLite full-text
  stage is built) the dense passage vector.
- `fulltext_index_state`: backend, model, collection identifier and
  `pending`/`ready` status per document.

All four child tables use `ON DELETE CASCADE` referencing `documents.id`.
For Qdrant, document deletion **first** deletes the matching external points
and only then deletes SQL data. A failing Qdrant deletion stops SQL deletion
rather than silently leaving an orphan. As with any dual-store architecture,
a production outbox/reconciliation job is recommended for power failures
between external deletion and the SQL commit.

For legacy indexes, existing passage vectors are preserved. New summary
vectors are generated lazily (one per document) when a query is run, without
re-embedding all passages. `update_document_summary()` invalidates the old
summary vector; it is regenerated when next used for similarity search.

## Limitations and validation

- Summary-first retrieval can **miss relevant evidence** when a short summary
  omits the facts necessary to answer a specialised question. Use full scan
  for validation/recall-critical investigations, and tune `summary_top_n`
  on a labelled retrieval test set.
- The default summary is **extractive**, not an LLM-authored comprehensive
  abstract. Consider manually reviewing material document summaries.
- Only documents embedded with the current model are eligible; a change in
  model requires re-indexing to avoid incompatible vector spaces.
- Local Qdrant embedded mode can lock its data directory across processes;
  use a remotely hosted Qdrant server for multi-worker deployments.
- SQLite and external Qdrant do not provide one shared transaction. Monitor
  partial failures, reconcile orphaned points and maintain deletion audit logs.
- Scanned PDFs without extractable text require OCR prior to indexing.

Run focused tests:

```bash
pytest -q tests/test_rag_index.py tests/test_two_stage_document_rag.py
```

Use Data Insights' **LLM monitoring** expander to inspect retrieval stage,
eligible document count, shortlist size and returned passage count (no raw
PDF text or embedding vectors are included in the trace).

For a remote Qdrant instance, set `STRATFLOW_RAG_QDRANT_URL` and
`STRATFLOW_QDRANT_API_KEY` in `~/stratflow/.env`, rather than storing secrets in YAML.
The application reads these during configuration loading.
