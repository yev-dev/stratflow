# Document Intelligence — one integrated workspace, four entry points

**StratFlow v0.20.0** restores Document Intelligence as a built-in application
workspace and extends it to Jupyter, Excel and the public Python library. The
standalone `plugins/document_intelligence/` folder is **an internal pluggable
core**, not an alternative application that must be launched separately.

## Shared implementation

```text
Streamlit dashboard  Jupyter notebook 27   Excel/xlwings VBA   Python library
       |                  |                      |                 |
       +------------------+----------------------+-----------------+
                                    |
                  DocumentIntelligenceService (portable)
                   /            |              \
            DocumentRepository QuestionEngine  ReportExporter
                   |            |               |
        StratFlow SQLite/     StratFlow      Word / PDF
        NumPy + Qdrant        LangGraph
                   |            |
            independent     LiteLLM model
            embeddings      from active host config
```

The Streamlit sidebar injects its chosen LLM into the active Document
Intelligence page; desktop Excel is a separate Python process and uses its own
local configuration/Control sheet settings. Both share the configured SQLite
library when they use the same StratFlow home and `rag.sqlite_path`.

## Main dashboard

`config/base.yaml` includes `Document Intelligence` in `dashboard.enabled_tabs`.
Start the application with:

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e '.[dev,notebooks,excel,reporting,market_data,rl]'
python -m streamlit run dashboard/app.py
```

The workspace retains documents and reference collections, indexing, category
management, summary editing, re-indexing, semantic-only search, two-stage RAG,
bounded agent tools, market-data charts, and PDF/DOCX export.

## Reusable Python library

```python
from stratflow.config import load_app_config
from stratflow.document_intelligence import create_document_intelligence, DocumentInput, Question

svc = create_document_intelligence(load_app_config())
print(svc.document_types())
print(svc.list_documents(scope="main"))

# Requires a configured embedding provider:
# svc.ingest([DocumentInput("research.md", b"A brief research note.",
#                           document_type="Research Note")],
#            embedding_model="ollama/nomic-embed-text")

# Semantic search works without an LLM (but still requires embeddings):
# hits = svc.search("spread widening", embedding_model="ollama/nomic-embed-text")

# Host model must be enabled for grounded RAG:
# answer = svc.ask(Question(prompt="Summarise indexed credit risks"))
```

No LangGraph, LiteLLM, embedding implementation, Excel or Streamlit code is
imported by the portable service package itself. Only StratFlow-specific
adapters need those integrations. The `stratflow.document_intelligence` facade
is the stable import path for people using the complete application.

## JupyterLab

`notebooks/27_document_intelligence_jupyter_excel.ipynb` works **offline** with
a temporary SQLite index and stub embeddings. It exercises source/reference
libraries, semantic retrieval, summary editing and the Excel-facing Python API.
A separate live RAG cell defaults to `False` to prevent unintended remote calls.
The Tools dashboard's Jupyter launcher can open it on a trusted local machine.

## Desktop Excel

Open `excel/StratFlow_Excel_Starter.xlsx` and use:

- **DocumentIntelligence**: editable document path, scope, type, query,
  embedding model, document IDs, reference ID, report configuration, status.
- **DocumentResults**: source metadata, retrieval citations, LLM answer and
  evidence rows.

Install xlwings (`pip install -e '.[excel]'`, `xlwings addin install`), save
as `.xlsm`, then import `excel/vba/StratFlowMacros.bas` in trusted desktop
Excel. Invoke `SF_Documents_Import`, `SF_Documents_List`,
`SF_Documents_Types`, `SF_Documents_Search`, `SF_Documents_Ask`,
`SF_Documents_Reindex`, `SF_Documents_UpdateSummary`, or
`SF_Documents_Delete`.

These eight commands call `StratFlowExcelService` and the same portable service
used by Streamlit. They do **not** duplicate the retrieval/business algorithms.
The Excel bridge is Python-driven with a small VBA RunPython launcher; it is
not a compiled `.xlam` or Office web add-in. Word/PDF generation is optional
and refuses to overwrite an existing report; deletion requires typing `DELETE`.

## Data migration and security

The legacy `data/insights.sqlite3` index remains in place, with no forced ID
changes. Both the original main collection and separate reference corpus are
accessible. Embeddings must be compatible with the model used to index each
file. No raw price series are sent to a language model by the Excel bridge.
Avoid saving model tokens in workbooks. Use local environmental credentials.

## Offline verification and limitations

Tests cover portable-service contracts, actual SQLite document index, Excel
service facade and macro wiring. The Jupyter notebook was executed without
using a real LLM or Qdrant server. Live Streamlit/Excel UI and hosted inference
still require end-to-end tests on a Python 3.11 environment with dependencies.
