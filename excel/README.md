# StratFlow Excel — Python integration with desktop Excel

StratFlow is a **unified production and research workspace**. The Excel integration
uses **xlwings (open source)** to call the exact same Python services as the Streamlit
UI, Jupyter notebooks and headless CLI. It does **not** introduce a second set of
anomaly, gap-filling or approval algorithms.

> Supported Excel host: Microsoft Excel desktop on **Windows/macOS** using xlwings
> RunPython + the standard xlwings add-in. This project does **not** ship a compiled
> `.xlam` or Office web add-in. The included VBA is a minimal Python launcher.
> xlwings worksheet UDFs are Windows-only; this integration uses VBA macros on both
> Windows and macOS. Check xlwings' current licence for commercial deployment.

## Install

1. Create `start_flow`: `conda env create -f environment.yml && conda activate start_flow`.
2. From project root: `python -m pip install -e ".[excel,notebooks,reporting,market_data,rl]"`.
3. Run **`xlwings addin install`** (Excel must be closed during installation).
4. Use `stratflow_excel demo` to test without Excel.
5. Open **`excel/StratFlow_Excel_Starter.xlsx`** in **desktop Excel**.
6. **Save As → Excel Macro-Enabled Workbook (*.xlsm)**. Open Excel VBA editor
   (Alt+F11 on Windows / Developer > Visual Basic on macOS), import
   **`excel/vba/StratFlowMacros.bas`**, and save.
7. In the xlwings ribbon settings, select the **start_flow Python interpreter**
   and optionally the Conda environment. The `stratflow` module must be importable
   in that interpreter. Trust only this workbook's macros.
8. From **Developer > Macros**, run the named `SF_*` operations. Optionally assign
   those macros to Form Control buttons or a custom Excel ribbon. The Control sheet
   is a command dashboard, not a dynamic Python-generated native Ribbon.

If macOS reports a RunPython support issue, run `xlwings runpython install` as
specified in the xlwings documentation. Do not store model API tokens in Excel;
set them via `~/stratflow/.env` or environment variables. **The Streamlit sidebar
model choice is session-local and is not automatically visible to another
Excel process**. Set B17/B18/B19 to provide a model override; credentials still
come from the environment.

## Workbook layout

| Sheet | Role |
|---|---|
| `Control` | Editable parameters B3:B20 and status B23; macro list on right |
| `SourceData` | Date in A; one vendor per additional column B..N |
| `ProxyData` | Optional date/proxy data for proxy gap methods |
| `Results` | All output tables, quality reports, model outputs and time series |
| `Labels` | Independently reviewed anomaly dates in A2:A for detector evaluation |

Control values:

| Cell | Meaning | Example |
|---|---|---|
| B3 | Asset ID | EQUITY_DEMO |
| B4 | Asset class | EQUITY / FXSPOT / CREDIT / GOV_BONDS |
| B5 | Workflow mode | deterministic / llm / rl |
| B6 | Anomaly method | statistical / ml / vector / rag |
| B7 | Gap-fill method | forward_fill / kalman / proxy_direct |
| B8 | Persisted construction run ID | populated by `SF_StartConstruction` |
| B9 | Vendor priority, comma-separated | Sim_Bloomberg,Sim_Refinitiv |
| B10 | Human actor for Gate 1 / Gate 2 | Analyst_1 |
| B11 | Final human decision | approved / rejected |
| B12 | Market ticker | AAPL |
| B13 | Market data provider | local or yahoo |
| B14 | Agent ID | anomaly_detection |
| B15 | Prompt (instructions, not raw prices) | Review stored series ID 123 |
| B16 | Optional workflow ID (instead of an agent) | quality_then_repair |
| B17 | LiteLLM provider | ollama / openai / deepseek |
| B18 | LiteLLM model | ollama_chat/llama3.2 |
| B19 | Enable LLM | yes / no |
| B20 | Allow future information in offline historical repair | yes / no |
| B23 | Latest macro status / errors | read-only output |

## Suggested first example

1. Load realistic synthetic data in `SourceData` (default sample is deliberately
   short; replace with at least ~100 observations for meaningful anomaly screening).
2. Run `SF_AnomalyDetection` to inspect scores in `Results`.
3. Run `SF_GapFillPreview` to preview a numerically repaired series **without publishing**.
4. Run `SF_ResearchCompare`, `SF_ModelBacktest` or `SF_ModelDrift` to compare methods.
5. To make a governed time series, run `SF_StartConstruction` and copy/run ID from B8.
6. Optionally run `SF_AdviseSources`, set explicit source priority in B9, then
   `SF_ApproveSources` (first named human approval).
7. Select method B7; optionally supply `ProxyData`, run `SF_AttachProxy`, then optionally `SF_AdviseGapMethod` and `SF_ProposeCandidate`. Review
   `SF_CompareConstruction` before making the final decision.
8. Review results in the dashboard/history; set B11 to `approved` or `rejected`,
   B10 to the reviewer, and invoke `SF_FinalDecision` (second named approval).

**Important:** The Excel bridge never stores a private `LLM` reasoning trace or
raw time series in a model prompt. Construction state and decisions remain in
StratFlow SQLite. Do not enable macros in untrusted workbooks or open JupyterLab
from a remotely accessible unprotected Streamlit installation.

## Supported features

- Production: persisted multi-vendor construction, source selection, anomaly
  screening, proxy attachment, gap-fill proposals, source/final approvals,
  history, approved series inspection.
- Research: gap-fill comparison, resampling, time-series experimentation.
- Evaluation: gap reconstruction backtests; Available macros for reconstruction backtests, chronological drift screening
  and labelled detector evaluation (independent dates entered in `Labels`).
- Agents: any configured agent or workflow through `SF_RunAgent`, with approved
  tool registry and a JSON-safe, bounded instruction.
- Market data: providers registered by the StratFlow market-data factory.
- Future methods: add a new `StratFlowExcelService` method and one thin workbook
  entry point; no duplicated quantitative code.

Use `stratflow_excel capabilities`, `stratflow_excel setup`,
`stratflow_excel export-template --output ./my_excel_files` and
`stratflow_excel demo` to validate or export the Python-side integration. See also
`docs/PRODUCTION_RESEARCH_TOOLS_EXCEL.md`.

### Security and limitations

- Excel macros can run arbitrary Python via xlwings; use trusted local workbooks.
- The starter `.xlsx` has **no embedded VBA**. Import the included `.bas` and
  save as `.xlsm` to activate it; the compiled `.xlam` is provided by xlwings.
- xlwings open-source desktop mode requires a local Python installation and
  Microsoft Excel. Excel on the web is **not** supported by this adapter.
- Controls are fixed workbook cells rather than a custom ribbon UI. xlwings
  itself provides the standard add-in ribbon.
- Live LLMs, JupyterLab and desktop Excel require installation/OS and have not
  been exercised in this headless build environment.

## Document Intelligence in Excel

The starter workbook now contains **DocumentIntelligence** (editable controls) and
**DocumentResults** (evidence/results) sheets. All eight `SF_Documents_*` macros
call `StratFlowExcelService`, which composes the same portable
`DocumentIntelligenceService` used by the dashboard and Jupyter notebook 27.

| Cell | Parameter | Usage |
|---|---|---|
| `B3` | Local document path | One explicit PDF, Word, Markdown, text or CSV file |
| `B4` | Scope | `main` / `reference` |
| `B5` | Category | `Research Note`, `Market Analysis`, `Reference Document`, etc. |
| `B6` | Query | Free-text semantic query or bounded RAG instruction |
| `B7` | Embedding model | Blank = application setting; re-index when changing |
| `B8` | Top passages | Default 5 |
| `B9` | Document IDs | Optional comma-separated search filter; required for destructive actions |
| `B10` | Reference ID | Optional separately indexed comparison reference |
| `B11` / `B12` | Report format/output | `docx` or `pdf`, optional **new** local path; no overwrite |
| `B13` | Full scan | `yes` / `no` for semantic search |
| `B14` | Delete confirmation | Must be exactly `DELETE` |
| `B15` | Summary | Editable replacement for a selected document's summary |
| `B16` | ReAct | `yes` / `no`; only registered tools are available |
| `B18` | Status | Last Document Intelligence operation |

Available macros: `SF_Documents_List`, `SF_Documents_Types`,
`SF_Documents_Import`, `SF_Documents_Search`, `SF_Documents_Ask`,
`SF_Documents_Reindex`, `SF_Documents_UpdateSummary`, `SF_Documents_Delete`.

**No separate Excel-side RAG implementation** exists. Indexing, retrieval,
question answering and report generation use the same host adapters and SQLite
index. Excel reads model configuration from the local Python profile and Control
sheet B17–B19, not from the Streamlit session; never store access tokens in cells.
