"""Excel command entry points called by the standard xlwings RunPython VBA bridge.

This module contains *only* workbook I/O. Python service API lives in facade.py.
Microsoft Excel must be running on Windows/macOS with the xlwings add-in.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from typing import Callable

import numpy as np
import pandas as pd

from stratflow.config import load_app_config
from stratflow.excel.facade import StratFlowExcelService


# Workbook addresses are fixed and documented in excel/README.md.
_FIELDS = {
    "asset": "B3", "asset_class": "B4", "mode": "B5", "detector": "B6",
    "gap_method": "B7", "run_id": "B8", "sources": "B9", "actor": "B10",
    "decision": "B11", "ticker": "B12", "market_provider": "B13",
    "agent": "B14", "prompt": "B15", "workflow": "B16",
    "llm_provider": "B17", "llm_model": "B18", "llm_enabled": "B19",
    "allow_lookahead": "B20",
}


def _book():
    try:
        import xlwings as xw
    except ImportError as exc:
        raise RuntimeError("Install the optional excel extra: pip install -e '.[excel]'") from exc
    return xw.Book.caller()


def _value(book, key: str, default: str = "") -> str:
    value = book.sheets["Control"].range(_FIELDS[key]).value
    return str(value).strip() if value is not None else default


def _truthy(value: str) -> bool:
    return value.casefold() in {"yes", "true", "1", "on", "approved"}


def _service(book) -> StratFlowExcelService:
    """Reuse CLI/profile configuration; never read API secrets from Excel cells."""
    config = load_app_config()
    provider, model = _value(book, "llm_provider"), _value(book, "llm_model")
    enabled = _truthy(_value(book, "llm_enabled"))
    if (provider and provider != config.llm.provider) or model or enabled:
        from stratflow.clients.models import configure_llm
        llm = configure_llm(config.llm, provider=provider or config.llm.provider,
                            model=model or config.llm.model)
        config = replace(config, llm=replace(llm, enabled=enabled),
                         construction=replace(config.construction,
                                              llm_context_enabled=enabled))
    return StratFlowExcelService(config)


def _source_frame(book, sheet_name: str = "SourceData") -> pd.DataFrame:
    """Convert date + vendor columns into numeric dated columns. Blanks stay NaN."""
    table = book.sheets[sheet_name].range("A1").expand("table").value
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        raise ValueError(f"{sheet_name}: date and value columns are required")
    headers = [str(value).strip() if value is not None else "" for value in table[0]]
    if len(headers) < 2 or headers[0].lower() != "date" or not all(headers[1:]):
        raise ValueError(f"{sheet_name} first row must be: date, source_1, ...")
    if len(headers) != len(set(headers)):
        raise ValueError("Excel column headers must be unique")
    if len(table) > 100001 or len(table) < 4:
        raise ValueError("Provide 3..100000 dated observations")
    observed = table[1:]
    if any(not row or row[0] is None for row in observed):
        raise ValueError("Every row must have a date; represent gaps with blank VALUE cells")
    dates = pd.to_datetime([row[0] for row in observed], errors="raise", utc=True).tz_convert(None)
    if dates.has_duplicates:
        raise ValueError("Duplicate dates are not permitted")
    columns = {}
    for n, header in enumerate(headers[1:], start=1):
        raw = [row[n] if n < len(row) else None for row in observed]
        if any(isinstance(v, str) and v.strip().startswith(("=", "+", "@")) for v in raw):
            raise ValueError("Excel input values must be numeric, not formulas or expressions")
        columns[header] = pd.to_numeric(pd.Series(raw).replace("", np.nan), errors="raise").to_numpy(dtype=float)
    return pd.DataFrame(columns, index=pd.DatetimeIndex(dates, name="date")).sort_index()


def _as_excel(value):
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(value).to_pydatetime()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str) and value.startswith(("=", "+", "@")):
        return "'" + value  # avoid spreadsheet formula injection
    return value


def _write_table(book, sheet_name: str, result: pd.DataFrame | pd.Series) -> None:
    if isinstance(result, pd.Series):
        result = result.rename(result.name or "value").to_frame()
    frame = result.copy()
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()
    frame = frame.reset_index(drop=True)
    rows = [[_as_excel(v) for v in row] for row in frame.itertuples(index=False, name=None)]
    sheet = book.sheets[sheet_name]
    sheet.range("A1").expand("table").clear_contents()
    sheet.range("A1").value = [list(map(str, frame.columns)), *rows]
    sheet.autofit()


def _message(book, text: str) -> None:
    book.sheets["Control"].range("B23").value = text[:4000]


def _perform(action: Callable, *, context: str) -> None:
    book = _book()
    try:
        service = _service(book)
        action(book, service)
    except Exception as exc:
        _message(book, f"ERROR [{context}]: {type(exc).__name__}: {exc}")
        raise  # VBA receives an error; caller cannot mistake it for success


def show_capabilities() -> None:
    _perform(lambda book, service: _write_table(book, "Results", service.capabilities()),
             context="capabilities")


def screen_anomalies() -> None:
    def run(book, service):
        frame = _source_frame(book)
        source = _value(book, "sources").split(",")[0].strip() or frame.columns[0]
        if source not in frame:
            raise ValueError(f"Select an existing source column: {list(frame)}")
        values, summary = service.anomaly(frame[source], _value(book, "detector", "statistical"))
        _write_table(book, "Results", values)
        _message(book, f"Anomaly screening completed on {source}: {summary}")
    _perform(run, context="anomaly")


def fill_gaps() -> None:
    def run(book, service):
        frame = _source_frame(book)
        source = _value(book, "sources").split(",")[0].strip() or frame.columns[0]
        proxy_frame = _source_frame(book, "ProxyData") if _value(book, "gap_method").startswith("proxy_") else None
        proxy = proxy_frame.iloc[:, 0] if proxy_frame is not None else None
        result = service.gap_fill(frame[source], method=_value(book, "gap_method", "forward_fill"),
                                  proxy=proxy,
                                  allow_lookahead=_truthy(_value(book, "allow_lookahead")))
        _write_table(book, "Results", result)
        _message(book, f"Gap filling previewed on {source}. Not an approved production series.")
    _perform(run, context="gap_fill")


def research_compare() -> None:
    def run(book, service):
        frame = _source_frame(book)
        _write_table(book, "Results", service.research(frame.iloc[:, 0]))
        _message(book, "Research comparison complete; results are experimental only.")
    _perform(run, context="research")


def evaluation_backtest() -> None:
    def run(book, service):
        frame = _source_frame(book)
        _write_table(book, "Results", service.backtest(frame.iloc[:, 0]))
        _message(book, "Backtest complete; independent out-of-sample validation still required.")
    _perform(run, context="evaluation")


def resample_data() -> None:
    def run(book, service):
        frame = _source_frame(book)
        _write_table(book, "Results", service.resample(frame.iloc[:, 0], frequency="W-FRI"))
        _message(book, "Weekly price-level resampling previewed using last observation.")
    _perform(run, context="resample")


def model_drift() -> None:
    """Compare earlier vs later observations of the selected source."""
    def run(book, service):
        frame = _source_frame(book)
        value = frame.iloc[:, 0]
        boundary = int(len(value) * 0.65)
        if boundary < 20 or len(value) - boundary < 20:
            raise ValueError("At least ~60 observations are needed for drift screening")
        summary = service.drift(value.iloc[:boundary], value.iloc[boundary:])
        _write_table(book, "Results", pd.DataFrame([summary]))
        _message(book, "Chronological 65/35 reference/current drift comparison complete.")
    _perform(run, context="model_drift")


def evaluate_detectors() -> None:
    """Use reviewed anomalous dates in Labels!A2:A to evaluate detector accuracy."""
    def run(book, service):
        frame = _source_frame(book)
        labels = book.sheets["Labels"].range("A1").expand("down").value
        known = pd.to_datetime([value for value in labels[1:] if value is not None], utc=True)
        if len(known) == 0:
            raise ValueError("Add independently reviewed anomaly dates to Labels A2:A")
        comparison = service.evaluate_detectors(frame.iloc[:, 0], list(known))
        _write_table(book, "Results", comparison)
        _message(book, "Labelled detector comparison complete. Inspect error column.")
    _perform(run, context="evaluate_detectors")


def market_history() -> None:
    def run(book, service):
        ticker = _value(book, "ticker")
        rows = service.market_data(ticker, provider=_value(book, "market_provider", "local"))
        _write_table(book, "Results", rows)
        _message(book, f"Retrieved market data for {ticker}")
    _perform(run, context="market")


def list_stored_series() -> None:
    _perform(lambda book, service: _write_table(book, "Results", service.list_series()),
             context="stored_series")


def fetch_stored_series() -> None:
    def run(book, service):
        series_id = _value(book, "run_id")
        _write_table(book, "Results", service.get_series(series_id))
        _message(book, f"Loaded saved series {series_id}; data was not modified.")
    _perform(run, context="fetch_series")


def start_construction() -> None:
    def run(book, service):
        frame = _source_frame(book)
        rid = service.start_construction(_value(book, "asset", "EQUITY"),
                                          {col: frame[col] for col in frame.columns},
                                          asset_class=_value(book, "asset_class", "EQUITY"),
                                          mode=_value(book, "mode", "deterministic"),
                                          detector=_value(book, "detector", "statistical"))
        book.sheets["Control"].range(_FIELDS["run_id"]).value = rid
        _message(book, f"Created construction run {rid}; source approval required.")
    _perform(run, context="start_construction")


def inspect_run() -> None:
    def run(book, service):
        info = service.construction_state(_value(book, "run_id"))
        quality = pd.DataFrame([{"source": c["source"], **c["quality"]}
                                for c in info.get("candidates", [])])
        _write_table(book, "Results", quality)
        _message(book, f"Run {info['run_id']}, stage={info['stage']}.")
    _perform(run, context="inspect_run")


def list_construction_runs() -> None:
    _perform(lambda book, service: _write_table(book, "Results", service.construction_runs()),
             context="list_runs")


def advise_sources() -> None:
    def run(book, service):
        advice = service.construction_advice(_value(book, "run_id"), stage="source_selection")
        _message(book, f"{advice['recommendation']}: {advice['explanation']}")
    _perform(run, context="advise_sources")


def approve_sources() -> None:
    def run(book, service):
        sources = [s.strip() for s in _value(book, "sources").split(",") if s.strip()]
        service.approve_sources(_value(book, "run_id"), sources,
                                actor=_value(book, "actor"))
        _message(book, "Source priority approved. Next stage: gap repair proposal.")
    _perform(run, context="approve_sources")


def propose_candidate() -> None:
    def run(book, service):
        service.propose_candidate(_value(book, "run_id"),
                                  method=_value(book, "gap_method", "forward_fill"),
                                  allow_lookahead=_truthy(_value(book, "allow_lookahead")))
        _message(book, "Repair candidate generated. Final human approval still required.")
    _perform(run, context="propose")


def advise_gap_method() -> None:
    def run(book, service):
        advice = service.construction_advice(_value(book, "run_id"), stage="gap_filling")
        _message(book, f"Recommended method: {advice['recommendation']}. {advice['explanation']}")
    _perform(run, context="advise_gap")


def compare_construction() -> None:
    def run(book, service):
        data = service.construction_compare(_value(book, "run_id"))
        _write_table(book, "Results", data)
        _message(book, "Before/after construction comparison retrieved for final review.")
    _perform(run, context="compare_construction")


def attach_proxy() -> None:
    def run(book, service):
        proxy = _source_frame(book, "ProxyData").iloc[:, 0]
        service.attach_proxy(_value(book, "run_id"), proxy, actor=_value(book, "actor"))
        _message(book, "User-supplied proxy attached to construction run.")
    _perform(run, context="attach_proxy")


def finalize_construction() -> None:
    def run(book, service):
        decision = _value(book, "decision").lower()
        if decision not in {"approved", "rejected"}:
            raise ValueError("Control B11 must be explicitly 'approved' or 'rejected'")
        result = service.finalize(_value(book, "run_id"), approve=decision == "approved",
                                  actor=_value(book, "actor"))
        _message(book, f"Final human decision recorded: {decision}. Series ID: {result}")
    _perform(run, context="finalize")


def run_agent() -> None:
    def run(book, service):
        prompt = _value(book, "prompt")
        response = service.agent(prompt, agent_id=_value(book, "agent", "anomaly_detection"),
                                 workflow_id=_value(book, "workflow"),
                                 llm_enabled=_truthy(_value(book, "llm_enabled")))
        _write_table(book, "Results", pd.DataFrame([response]))
        _message(book, "Agent execution recorded in SQLite; run ID is in Results.")
    _perform(run, context="agent")


# Document Intelligence workbook commands. This layer contains Excel I/O only;
# all indexing, RAG, and reporting business behaviour is delegated to facade.py.
_DOC_FIELDS = {
    "path": "B3", "scope": "B4", "type": "B5", "question": "B6",
    "embedding": "B7", "limit": "B8", "ids": "B9", "reference": "B10",
    "format": "B11", "report_path": "B12", "scan": "B13",
    "delete_confirmation": "B14", "summary": "B15", "react": "B16",
}


def _doc_value(book, key: str, default: str = "") -> str:
    value = book.sheets["DocumentIntelligence"].range(_DOC_FIELDS[key]).value
    return str(value).strip() if value is not None else default


def _doc_ids(book) -> tuple[str, ...]:
    return tuple(x.strip() for x in _doc_value(book, "ids").split(",") if x.strip())


def _doc_message(book, message: str) -> None:
    book.sheets["DocumentIntelligence"].range("B18").value = message[:3500]


def _doc_execute(action: Callable, *, context: str) -> None:
    book = _book()
    try:
        action(book, _service(book))
    except Exception as exc:
        _doc_message(book, f"ERROR [{context}]: {type(exc).__name__}: {exc}")
        raise


def document_list() -> None:
    """List main or reference collection entries in the dedicated output sheet."""
    def run(book, service):
        frame = service.documents(scope=_doc_value(book, "scope", "main"))
        _write_table(book, "DocumentResults", frame)
        _doc_message(book, f"Listed {len(frame)} indexed documents")
    _doc_execute(run, context="document_list")


def document_types() -> None:
    _doc_execute(lambda book, service: _write_table(book, "DocumentResults", service.document_types()),
                 context="document_types")


def document_ingest() -> None:
    def run(book, service):
        record = service.ingest_document(
            _doc_value(book, "path"), scope=_doc_value(book, "scope", "main"),
            document_type=_doc_value(book, "type", "Reference Document"),
            embedding_model=_doc_value(book, "embedding") or None)
        _write_table(book, "DocumentResults", pd.DataFrame([record]))
        _doc_message(book, f"Indexed {record.get('name', 'document')} · ID {record.get('id', '')}")
    _doc_execute(run, context="document_ingest")


def document_search() -> None:
    def run(book, service):
        frame = service.search_documents(
            _doc_value(book, "question"), scope=_doc_value(book, "scope", "main"),
            embedding_model=_doc_value(book, "embedding") or None,
            document_ids=_doc_ids(book),
            limit=int(_doc_value(book, "limit", "5")),
            full_scan=_truthy(_doc_value(book, "scan", "no")))
        _write_table(book, "DocumentResults", frame)
        _doc_message(book, f"Retrieved {len(frame)} evidence passages (no LLM used)")
    _doc_execute(run, context="document_search")


def document_ask() -> None:
    """Answer and optionally export Word/PDF in the *same* Python execution."""
    def run(book, service):
        question = _doc_value(book, "question")
        answer = service.ask_documents(
            question, document_ids=_doc_ids(book),
            reference_document_id=_doc_value(book, "reference") or None,
            use_react=_truthy(_doc_value(book, "react", "no")))
        rows = [{"type": "answer", "document": "", "citation": "",
                 "text": answer.answer, "model": answer.model}]
        rows.extend({"type": "evidence", "document": h.document,
                     "citation": h.citation, "text": h.text[:1500], "model": answer.model}
                    for h in answer.sources)
        _write_table(book, "DocumentResults", pd.DataFrame(rows))
        requested = _doc_value(book, "report_path")
        if requested:
            from pathlib import Path
            kind = _doc_value(book, "format", "docx").lower()
            if kind not in {"docx", "pdf"}:
                raise ValueError("Report format must be docx or pdf")
            target = Path(requested).expanduser().resolve()
            if target.suffix.lower() != "." + kind or not target.parent.is_dir():
                raise ValueError("Report output path must exist and match the selected format")
            if target.exists():
                raise FileExistsError("Refusing to overwrite existing report; use another filename")
            content = service.export_document_answer(answer, question, format=kind)
            target.write_bytes(content)
            _doc_message(book, f"Grounded answer and {kind.upper()} report: {target}")
        else:
            _doc_message(book, f"Grounded answer generated with {answer.model}; {len(answer.sources)} citations")
    _doc_execute(run, context="document_ask")


def document_reindex() -> None:
    def run(book, service):
        if not _doc_ids(book):
            raise ValueError("Provide document IDs to re-index in B9")
        frame = service.reindex_documents(_doc_ids(book),
                    embedding_model=_doc_value(book, "embedding") or None)
        _write_table(book, "DocumentResults", frame)
        _doc_message(book, f"Re-indexed {len(frame)} selected documents")
    _doc_execute(run, context="document_reindex")


def document_update_summary() -> None:
    def run(book, service):
        ids = _doc_ids(book)
        if len(ids) != 1 or not _doc_value(book, "summary"):
            raise ValueError("Provide exactly one ID in B9 and a summary in B15")
        ok = service.update_document_summary(ids[0], _doc_value(book, "summary"))
        _doc_message(book, "Summary updated" if ok else "Document not found")
    _doc_execute(run, context="document_update_summary")


def document_delete() -> None:
    def run(book, service):
        ids = _doc_ids(book)
        if not ids or _doc_value(book, "delete_confirmation") != "DELETE":
            raise ValueError("Provide document IDs and type DELETE in B14 to confirm")
        count = service.delete_documents(ids)
        _doc_message(book, f"Deleted {count} explicitly selected documents")
    _doc_execute(run, context="document_delete")
