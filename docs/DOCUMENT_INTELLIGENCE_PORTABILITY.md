# Document Intelligence — modular architecture and migration

## Status

The old Data Insights dashboard has been restored as **Document Intelligence**
and enabled as a first-class workspace. It preserves the existing document
index, RAG, LangGraph, reference comparison, market-data tool and reporting
implementations. No existing `data_insights` processor identifier, SQLite
index file, document ID, source file or stored vector is renamed.

## Layers

```text
Streamlit dashboard/tabs/document_intelligence.py   (presentation only)
                      |
          document_intelligence.DocumentIntelligenceService
               (independent use cases; validation)
                      |
        +-------------+------------------+
        |             |                  |
DocumentRepository  QuestionEngine   ReportExporter
        |             |                  |
 StratFlowIndex   StratFlowProcessor  StratFlowReport
 adapter          adapter             adapter
        |             |                  |
 SQLite/NumPy/    LangGraph+LiteLLM   Word/PDF charts
 optional Qdrant  RAG/restricted tools
```

The portable distribution is `plugins/document_intelligence/`. It has **zero
runtime dependencies** (Python 3.11+) and no `stratflow` imports. Integration
resides exclusively at `src/stratflow/integrations/document_intelligence.py`.
The main StratFlow wheel installs both packages; the plugin can also build
its own wheel independently.

## Migration to another application

1. Copy the entire `plugins/document_intelligence` directory and install
   `pip install -e ./plugins/document_intelligence`.
2. Write adapters conforming to `DocumentRepository`, `QuestionEngine`, and
   optionally `ReportExporter` Protocols, or reuse the StratFlow adapters and
   their dependencies in a host that embeds StratFlow.
3. Configure embedding/vector storage and LLM credentials in the new host
   (not in the portable core). The port contract supports both a main and a
   separate reference collection.
4. Construct `DocumentIntelligenceService(repository, engine, reports)` and
   call its use cases from any UI (Streamlit, Excel, FastAPI, CLI).
5. Import SQLite document data and source files if migrating existing
   libraries; indexes/reference IDs are not automatically exported. The core
   intentionally does not know the StratFlow storage layout.

See `plugins/document_intelligence/examples/embedded_usage.py` for a
self-contained example with in-memory ports.

## Design boundaries

- No database or model calls in the UI: upload, query, category maintenance and
  reports pass through the service facade.
- One active LLM: the global StratFlow sidebar passes session-scoped provider,
  model, mode and secrets into `StratFlowQuestionEngine`; there is no second
  provider selector in Document Intelligence.
- Embeddings remain independent from text generation. Re-index documents when
  changing embedding model.
- Main and reference collections have explicit scopes and separate retrieval.
- LangGraph and LiteLLM are host-specific *adapters*, not required by core.
- The core sends no raw series or documents to a model. The host answer engine
  controls shortlisting, passage context and evidence limits.
- Do not share DB/embedding credentials in exported reports or diagnostics.
- Report adapter works on the original typed StratFlow result without
  recreating chart or source logic in Streamlit.

## Tests and limits

The core runs without LangGraph/Streamlit. Host adapter integration tests use
SQLite with stub embeddings, and mock answer engines for offline execution.
Live remote LLM, Qdrant and Streamlit interaction require a configured host
environment. Portability means *replaceable adapters*, not that an unconfigured
portable core is itself a hosted RAG service.

## First-class StratFlow integrations (v0.20.0)

The portable component remains **installed inside StratFlow** and is not a
replacement for the application's Document Intelligence workspace. It is
exposed as `stratflow.document_intelligence`, used by the default dashboard,
and demonstrated in notebook 27. Excel macros now provide document library
management, upload, reference/main scoped search, grounded RAG, optional
Word/PDF output, re-indexing, summary updates and confirmed deletions.

All these entry points go through the same host-composed service and SQLite
index. Source scope, document IDs and model choices are explicit. Excel is a
separate process, so its local model config is not synchronized with a
Streamlit user session; tokens must be configured through secure local settings.
