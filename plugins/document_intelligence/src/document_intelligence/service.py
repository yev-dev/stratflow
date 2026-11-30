"""Portable application service: validates intent and delegates to explicit ports.

No Streamlit, LangGraph, SQLite, LiteLLM or StratFlow import occurs here.
Indexing, retrieval, LLM execution and report formatting remain replaceable.
"""
from __future__ import annotations
from typing import Iterable, Sequence
from .contracts import (Answer, DocumentInput, DocumentRepository, Evidence, Question,
                        QuestionEngine, ReportExporter)

VALID_SCOPES = frozenset({"main", "reference"})
VALID_EXTENSIONS = frozenset({"pdf", "docx", "txt", "md", "csv"})

class DocumentIntelligenceService:
    """UI-agnostic use cases for document ingestion, RAG, comparison and reports."""

    def __init__(self, repository: DocumentRepository, question_engine: QuestionEngine,
                 reports: ReportExporter | None = None, *, max_files: int = 100,
                 max_file_bytes: int = 25 * 1024 * 1024):
        self.repository = repository
        self.question_engine = question_engine
        self.reports = reports
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes

    def ingest(self, files: Iterable[DocumentInput], *, embedding_model: str) -> list[dict]:
        """Validate a batch before indexing; callers control UI and progress display."""
        batch = list(files)
        if not 1 <= len(batch) <= self.max_files:
            raise ValueError(f"Expected 1..{self.max_files} document files")
        names = set()
        for item in batch:
            if item.scope not in VALID_SCOPES:
                raise ValueError("Document scope must be main or reference")
            if item.scope == "reference" and item.document_type != "Reference Document":
                raise ValueError("Reference documents must use Reference Document type")
            if not item.name or item.name.startswith(".") or "/" in item.name or "\\" in item.name:
                raise ValueError("Document name must be a plain filename")
            if item.name.rsplit(".", 1)[-1].lower() not in VALID_EXTENSIONS:
                raise ValueError(f"Unsupported document format: {item.name}")
            if not item.content or len(item.content) > self.max_file_bytes:
                raise ValueError(f"Document is empty or exceeds size limit: {item.name}")
            key = (item.scope, item.name.lower())
            if key in names:
                raise ValueError(f"Duplicate document in upload batch: {item.name}")
            names.add(key)
        if not embedding_model.strip():
            raise ValueError("An embedding model must be selected")
        return [dict(self.repository.ingest(item, embedding_model=embedding_model))
                for item in batch]

    def list_documents(self, *, scope: str = "main", document_types: Sequence[str] = ()) -> list[dict]:
        if scope not in VALID_SCOPES:
            raise ValueError("Invalid document scope")
        return self.repository.list_documents(scope=scope, document_types=document_types)

    def document_types(self) -> list[str]:
        return self.repository.document_types()

    def add_document_type(self, name: str) -> str:
        if not name.strip():
            raise ValueError("Document type is required")
        return self.repository.add_document_type(name.strip())

    def delete_document_type(self, name: str) -> bool:
        return self.repository.delete_document_type(name)

    def set_document_type(self, ids: Sequence[str], name: str) -> int:
        if not ids:
            raise ValueError("No documents selected")
        return self.repository.set_document_type(ids, name)

    def delete_documents(self, ids: Sequence[str]) -> int:
        return sum(bool(self.repository.delete_document(id_)) for id_ in ids)

    def update_summary(self, document_id: str, summary: str) -> bool:
        return self.repository.update_summary(document_id, summary)

    def reindex(self, ids: Sequence[str], *, embedding_model: str) -> list[dict]:
        if not ids:
            raise ValueError("No documents selected")
        return self.repository.reindex(ids, embedding_model=embedding_model)

    def search(self, query: str, *, embedding_model: str, limit: int = 5,
               scope: str = "main", document_ids: Sequence[str] = (),
               document_types: Sequence[str] = (), full_scan: bool | None = None) -> list[Evidence]:
        if not query.strip():
            raise ValueError("Search query cannot be empty")
        if scope not in VALID_SCOPES or limit < 1:
            raise ValueError("Invalid search scope or limit")
        return self.repository.search(query, embedding_model=embedding_model, limit=limit,
                                      scope=scope, document_ids=document_ids,
                                      document_types=document_types, full_scan=full_scan)

    def ask(self, question: Question) -> Answer:
        if not question.prompt.strip():
            raise ValueError("Question must not be empty")
        if question.max_agent_steps not in range(1, 9):
            raise ValueError("ReAct agent step limit must be between 1 and 8")
        return self.question_engine.answer(question)

    def report(self, result: Answer, prompt: str, *, format: str) -> bytes:
        if format not in {"pdf", "docx"}:
            raise ValueError("Supported formats: pdf, docx")
        if self.reports is None:
            raise RuntimeError("Report exporter is not configured")
        return self.reports.render(result, prompt, format=format)
