# StratFlow v0.19.0 — Portable Document Intelligence

- Restores the Document Intelligence workspace (formerly Data Insights), enabled by default.
- Preserves indexed documents, reference collection, summary-first SQLite/NumPy RAG,
  optional Qdrant full-text passages, document metadata and categories.
- Supports semantic search independent of an LLM, plus grounded LangGraph/LiteLLM
  research, prompt templates, stored time-series and market-data tools, and DOCX/PDF exports.
- Uses the shared sidebar model settings and independently selected embedding model.
- Separates `plugins/document_intelligence` core (stdlib only) from the
  `stratflow.integrations.document_intelligence` production adapters.
- Includes independent plugin wheel, migration guide, and offline adapter tests.

Tests: 82 selected offline tests passed; 2 skipped due to unavailable LangGraph.
The selected regression set excludes live Streamlit/Jupyter/remote models and Qdrant.
Python 3.11 target; project wheels built with Python 3.13 using a compatibility override
for packaging only. Real Python 3.11 end-to-end integration is still required.
