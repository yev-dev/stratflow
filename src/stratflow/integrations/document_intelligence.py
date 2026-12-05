"""StratFlow-specific adapters for the independently distributable DI core.

This is the only layer allowed to import LangGraph, LiteLLM, config settings,
SQLite index, Qdrant or StratFlow report APIs. Other applications can replace
these ports without changing the portable ``document_intelligence`` package.
"""
from __future__ import annotations
from dataclasses import replace
from typing import Sequence

from document_intelligence import (Answer, DocumentInput, DocumentIntelligenceService,
                                   Evidence, Question)
from stratflow.config import AppConfig


class StratFlowDocumentRepository:
    """Host adapter preserving the existing two-stage document index and metadata."""

    def __init__(self, config: AppConfig):
        self.config = config

    def _index(self):
        from stratflow.processor.index import create_document_index
        return create_document_index(self.config.rag)

    def _embedding(self, model: str):
        from stratflow.clients import create_embedding_client
        from stratflow.clients.context import LLMContext
        from stratflow.clients.context import EmbeddingContext
        ctx = LLMContext.current()
        embedding_ctx = EmbeddingContext.current()
        if embedding_ctx and model == embedding_ctx.model:
            return embedding_ctx.embeddings
        if ctx and ctx.config.embedding is self.config.embedding and model == self.config.embedding.model:
            return ctx.embeddings
        return create_embedding_client(replace(self.config.embedding, model=model))

    def ingest(self, item: DocumentInput, *, embedding_model: str) -> dict:
        with self._index() as index:
            return index.ingest(item.name, item.content, self._embedding(embedding_model),
                                embedding_model=embedding_model,
                                document_type=item.document_type, scope=item.scope)

    def list_documents(self, *, scope: str = "main", document_types: Sequence[str] = ()) -> list[dict]:
        with self._index() as index:
            return index.list_documents(scope=scope,
                                        document_types=list(document_types) or None)

    def document_types(self) -> list[str]:
        with self._index() as index:
            return index.list_document_types()

    def add_document_type(self, name: str) -> str:
        with self._index() as index:
            return index.add_document_type(name)

    def delete_document_type(self, name: str) -> bool:
        with self._index() as index:
            return index.delete_document_type(name)

    def set_document_type(self, ids: Sequence[str], name: str) -> int:
        with self._index() as index:
            return index.set_document_type(list(ids), name)

    def delete_document(self, document_id: str) -> bool:
        with self._index() as index:
            return index.delete_document(document_id)

    def update_summary(self, document_id: str, summary: str) -> bool:
        with self._index() as index:
            return index.update_document_summary(document_id, summary)

    def reindex(self, ids: Sequence[str], *, embedding_model: str) -> list[dict]:
        with self._index() as index:
            return index.reindex_documents(list(ids), self._embedding(embedding_model),
                                           embedding_model=embedding_model)

    def search(self, query: str, *, embedding_model: str, limit: int,
               scope: str, document_ids: Sequence[str], document_types: Sequence[str],
               full_scan: bool | None) -> list[Evidence]:
        with self._index() as index:
            hits = index.search(query, self._embedding(embedding_model),
                                embedding_model=embedding_model, k=limit,
                                document_ids=list(document_ids) or None,
                                document_types=list(document_types) or None,
                                scope=scope, full_scan=full_scan)
        return [Evidence(document_id=hit.document_id, document=hit.document,
                         page=hit.page, chunk=hit.chunk, text=hit.text,
                         similarity=hit.similarity, scope=hit.scope,
                         document_type=hit.document_type) for hit in hits]


class StratFlowQuestionEngine:
    """Inject the active sidebar LLM configuration into the existing LangGraph RAG."""

    def __init__(self, config: AppConfig, *, processor: str = "data_insights"):
        self.config = config
        self.processor = processor

    def answer(self, question: Question) -> Answer:
        from stratflow.processor.workflows import create_processor
        with create_processor(self.processor, self.config) as worker:
            native = worker.run(
                question.prompt, document_ids=list(question.document_ids) or None,
                document_types=list(question.document_types) or None,
                reference_document_id=question.reference_document_id,
                series_id=question.series_id, market_query=question.market_query,
                allowed_tools=question.allowed_tools or None,
                stage_instructions=dict(question.stage_instructions),
                use_react=question.use_react, max_agent_steps=question.max_agent_steps)
        return Answer(
            answer=native.answer, model=native.model, tools=native.tools,
            sources=tuple(Evidence(document_id=hit.document_id, document=hit.document,
                                   page=hit.page, chunk=hit.chunk, text=hit.text,
                                   similarity=hit.similarity, scope=hit.scope,
                                   document_type=hit.document_type)
                          for hit in native.sources),
            market_data=native.market_data, charts=native.charts,
            document_retrieval=native.document_retrieval or {},
            trace_id=native.trace_id, native_result=native)


class StratFlowReportExporter:
    """Reuse embedded Word/PDF reporting and market-data charts."""

    def render(self, result: Answer, prompt: str, *, format: str) -> bytes:
        from stratflow.reporting import render_answer_report
        if result.native_result is None:
            raise ValueError("Report requires an answer from a configured StratFlow engine")
        return render_answer_report(result.native_result, prompt, format=format)


def create_document_intelligence(config: AppConfig, *, processor: str = "data_insights") -> DocumentIntelligenceService:
    """Composition root: all host dependencies are supplied here, not in core/UI."""
    return DocumentIntelligenceService(
        repository=StratFlowDocumentRepository(config),
        question_engine=StratFlowQuestionEngine(config, processor=processor),
        reports=StratFlowReportExporter())
