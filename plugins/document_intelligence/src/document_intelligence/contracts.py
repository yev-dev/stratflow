"""Technology-independent data transfer objects and service ports.

A host project supplies adapters implementing these structural Protocols.  This
module imports no frameworks, databases, embedding libraries or LLM SDKs.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

@dataclass(frozen=True)
class DocumentInput:
    name: str
    content: bytes
    document_type: str = "Reference Document"
    scope: str = "main"

@dataclass(frozen=True)
class Evidence:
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

@dataclass(frozen=True)
class Question:
    prompt: str
    document_ids: tuple[str, ...] = ()
    document_types: tuple[str, ...] = ()
    reference_document_id: str | None = None
    series_id: str | None = None
    market_query: Any = None
    allowed_tools: tuple[str, ...] = ()
    use_react: bool = False
    max_agent_steps: int = 3
    stage_instructions: Mapping[str, str] = field(default_factory=dict)

@dataclass(frozen=True)
class Answer:
    answer: str
    model: str
    tools: tuple[str, ...] = ()
    sources: tuple[Evidence, ...] = ()
    market_data: tuple[Any, ...] = ()
    charts: tuple[Any, ...] = ()
    document_retrieval: Mapping[str, Any] = field(default_factory=dict)
    trace_id: str | None = None
    # Host-specific material used *only* by an optional report adapter.
    # Not sent to model, stored in index, or exposed in the portable API.
    native_result: Any = field(default=None, repr=False, compare=False)

class DocumentRepository(Protocol):
    """Source files, index metadata, categories, search and index maintenance."""
    def ingest(self, item: DocumentInput, *, embedding_model: str) -> Mapping[str, Any]: ...
    def list_documents(self, *, scope: str = "main", document_types: Sequence[str] = ()) -> list[dict[str, Any]]: ...
    def document_types(self) -> list[str]: ...
    def add_document_type(self, name: str) -> str: ...
    def delete_document_type(self, name: str) -> bool: ...
    def set_document_type(self, ids: Sequence[str], name: str) -> int: ...
    def delete_document(self, document_id: str) -> bool: ...
    def update_summary(self, document_id: str, summary: str) -> bool: ...
    def reindex(self, ids: Sequence[str], *, embedding_model: str) -> list[dict[str, Any]]: ...
    def search(self, query: str, *, embedding_model: str, limit: int,
               scope: str, document_ids: Sequence[str], document_types: Sequence[str],
               full_scan: bool | None) -> list[Evidence]: ...

class QuestionEngine(Protocol):
    """LLM, deterministic, or agentic question-answer provider."""
    def answer(self, question: Question) -> Answer: ...

class ReportExporter(Protocol):
    """Report rendering provider; optional in embedded deployments."""
    def render(self, result: Answer, prompt: str, *, format: str) -> bytes: ...
