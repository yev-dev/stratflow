# Document Intelligence — portable core

This package contains **only contracts and use-case orchestration**. It has no
runtime dependencies, no Streamlit imports, and no references to StratFlow,
LiteLLM, LangGraph, SQLite, Qdrant or a specific reporting library.

Install independently (Python 3.11+):

```bash
pip install -e plugins/document_intelligence
```

Move `plugins/document_intelligence/` to another repository unchanged.
Implement the `DocumentRepository`, `QuestionEngine`, and optional
`ReportExporter` structural protocols to bind to the host's storage, LLM,
retrieval and reporting implementations. See
`src/stratflow/integrations/document_intelligence.py` for the production
StratFlow adapter preserving the existing two-stage SQLite/NumPy/Qdrant RAG.

The portable core checks document formats, upload size/count, scopes, duplicate
names, and question bounds, and exposes ingestion, category CRUD, source
maintenance, retrieval, question answering and report exporting. The caller
owns authentication, persistence configuration and UI state.

**Data boundaries:** Source documents are embedded/stored only by the selected
repository adapter. The LLM adapter retrieves evidence and controls context;
using an alternate host requires the same policy. The core never sends any
price series or raw document bytes to an LLM by itself.
