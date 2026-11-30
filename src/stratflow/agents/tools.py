"""Allowlisted read-only tools that an LLM may select inside LangGraph."""

from collections.abc import Callable
from typing import ClassVar, Iterable

from stratflow.clients.embedding import EmbeddingClient
from stratflow.config import AppConfig
from stratflow.db.factory import create_db_store
from stratflow.processor.index import DocumentIndex, SourceHit
from stratflow.market_data.base import MarketDataQuery

from .contracts import ResearchToolService, ToolExecution, ToolInvocation
from .factory import create_tool_services


class ResearchTools:
    """LLMs choose names; application code controls arguments and execution."""

    DESCRIPTIONS: ClassVar[dict[str, str]] = {
        "search_documents": "Semantic search of indexed PDF, Word, Markdown, CSV, text",
        "compare_documents": "Compare a separately indexed reference document with main research evidence",
        "list_documents": "List currently indexed document names and embedding models",
        "list_series": "List available saved financial time series",
        "describe_series": "Calculate descriptive statistics for a stored time series",
    }

    def __init__(self, config: AppConfig, *, index: DocumentIndex,
                 embeddings: EmbeddingClient,
                 tool_services: Iterable[ResearchToolService] = ()):
        self.config = config
        self.index = index
        self.embeddings = embeddings
        self.extensions: dict[str, ResearchToolService] = {}
        for service in create_tool_services(config, extra=tool_services):
            for name in service.descriptions:
                if name in self.DESCRIPTIONS or name in self.extensions:
                    raise ValueError(f"Duplicate research tool registration: {name}")
                self.extensions[name] = service

    def names_for(self, processor: str) -> tuple[str, ...]:
        original = self.names(processor)
        extended = tuple(name for name, service in self.extensions.items()
                         if processor in service.processors)
        return original + extended

    def descriptions_for(self, processor: str) -> dict[str, str]:
        names = set(self.names_for(processor))
        return {**{key: value for key, value in self.DESCRIPTIONS.items() if key in names},
                **{key: service.descriptions[key] for key, service in self.extensions.items()
                   if key in names}}

    @staticmethod
    def names(processor: str) -> tuple[str, ...]:
        return (("search_documents", "compare_documents", "list_documents") if processor == "data_insights"
                else ("list_series", "describe_series"))

    def execute(self, name: str, *, prompt: str, document_ids: list[str] | None = None,
                series_id: str | None = None,
                document_types: list[str] | None = None,
                reference_document_id: str | None = None,
                market_query: MarketDataQuery | None = None) -> ToolExecution:
        if name in self.extensions:
            return self.extensions[name].execute(name, ToolInvocation(
                prompt, document_ids, document_types, reference_document_id,
                series_id, market_query,
            ))
        if name not in self.DESCRIPTIONS:
            raise ValueError(f"Tool is not allowed: {name}")
        handlers: dict[str, Callable[[], ToolExecution]] = {
            "search_documents": lambda: self._search(prompt, document_ids, document_types),
            "compare_documents": lambda: self._compare(
                prompt, document_ids, document_types, reference_document_id,
            ),
            "list_documents": self._documents,
            "list_series": self._series,
            "describe_series": lambda: self._describe(series_id),
        }
        return handlers[name]()

    def _search(self, prompt: str, ids: list[str] | None,
                types: list[str] | None) -> ToolExecution:
        hits = self.index.search(
            prompt, self.embeddings, embedding_model=self.config.embedding.model,
            k=self.config.rag.top_k, document_ids=ids,
            document_types=types, scope="main",
        )
        from stratflow.monitoring.llm_trace import trace_event
        retrieval = getattr(self.index, "last_retrieval", {})
        trace_event("document_retrieval", mode=retrieval.get("mode", "unknown"),
                    eligible=retrieval.get("eligible", 0),
                    shortlisted=retrieval.get("shortlisted", 0),
                    backend=retrieval.get("full_text_backend", "unknown"),
                    passage_count=len(hits))
        if not hits:
            return ToolExecution("search_documents", "No matching indexed passages were found.")
        content = "\n\n".join(
            f"[{hit.citation}] (similarity {hit.similarity:.3f})\n{hit.text}"
            for hit in hits
        )
        return ToolExecution("search_documents", content, tuple(hits))

    def _compare(self, prompt: str, ids: list[str] | None,
                 types: list[str] | None, reference_id: str | None) -> ToolExecution:
        if reference_id is None:
            return ToolExecution("compare_documents", "No reference document was selected")
        reference = self.index.search(
            prompt, self.embeddings, embedding_model=self.config.embedding.model,
            k=self.config.rag.top_k, document_ids=[reference_id], scope="reference",
        )
        if not reference:
            return ToolExecution("compare_documents", (
                "The reference document has no passages indexed with the current embedding "
                "model; re-index it before comparing."
            ))
        main: dict[tuple[str, int], SourceHit] = {}
        queries = [prompt, *(item.text[:800] for item in reference[:3])]
        for query in queries:
            for hit in self.index.search(
                query, self.embeddings, embedding_model=self.config.embedding.model,
                k=self.config.rag.top_k, document_ids=ids, document_types=types,
                scope="main",
            ):
                main.setdefault((hit.document_id, hit.chunk), hit)
        limit = max(self.config.rag.top_k * 3, 8)
        matched = list(main.values())[:limit]
        coverage = ""
        if ids and len(ids) > 1:
            # Reserve one passage per explicitly selected document before filling
            # spare slots with the existing relevance-ranked evidence.
            first_by_doc = {}
            for hit in main.values():
                first_by_doc.setdefault(hit.document_id, hit)
            priority = {}
            for doc_id in dict.fromkeys(ids):
                if len(priority) >= limit:
                    break
                hit = first_by_doc.get(doc_id)
                if hit is None:
                    extra = self.index.search(
                        prompt, self.embeddings, embedding_model=self.config.embedding.model,
                        k=1, document_ids=[doc_id], document_types=types, scope="main",
                    )
                    if not extra:
                        continue
                    hit = extra[0]
                priority[(hit.document_id, hit.chunk)] = hit
            matched = list((priority | main).values())[:limit]
            represented = {hit.document_id for hit in matched}
            missing = [k for k in dict.fromkeys(ids) if k not in represented]
            if missing:
                coverage = "\nSelected document IDs without supplied excerpts: " + ", ".join(missing)

        ref_text = "\n\n".join(
            f"[{hit.citation}] (similarity {hit.similarity:.3f})\n{hit.text}"
            for hit in reference
        )
        main_text = "\n\n".join(
            f"[{hit.citation}] (similarity {hit.similarity:.3f})\n{hit.text}"
            for hit in matched
        ) or "NO MATCHING MAIN-CORPUS PASSAGES; do not invent comparison claims."
        return ToolExecution(
            "compare_documents",
            "REFERENCE DOCUMENT EXCERPTS (the viewpoint to compare):\n" + ref_text
            + "\n\nMAIN INDEXED DOCUMENT EVIDENCE (independent views):\n" + main_text
            + coverage + "\n\nCompare agreements, disagreements, assumptions, time periods, "
            "and missing evidence. Cite each viewpoint separately.",
            tuple([*reference, *matched]),
        )

    def _documents(self) -> ToolExecution:
        rows = self.index.list_documents(scope="main")
        content = "\n".join(f"{row['name']} ({row['chunk_count']} passages, "
                            f"type {row['document_type']}, "
                            f"embedding {row['embedding_model']})" for row in rows)
        return ToolExecution("list_documents", content or "No indexed documents")

    def _series(self) -> ToolExecution:
        with create_db_store(self.config.database) as store:
            series = store.list_series()
        text = "\n".join(f"{item['series_id']}: {item['observations']} observations"
                         for item in series)
        return ToolExecution("list_series", text or "No stored time series")

    def _describe(self, series_id: str | None) -> ToolExecution:
        if not series_id:
            return ToolExecution("describe_series", "No series_id selected")
        with create_db_store(self.config.database) as store:
            series = store.select_series(series_id)
        if series.empty:
            return ToolExecution("describe_series", f"Series {series_id!r} has no observations")
        numeric = series.dropna()
        if numeric.empty:
            return ToolExecution("describe_series", f"Series {series_id!r} has only gaps")
        return ToolExecution("describe_series", (
            f"Series {series_id}; observations={len(series)}; missing={series.isna().sum()}; "
            f"from={series.index.min()}; to={series.index.max()}; "
            f"mean={numeric.mean():.7g}; standard_deviation={numeric.std():.7g}; "
            f"minimum={numeric.min():.7g}; maximum={numeric.max():.7g}; "
            f"latest={numeric.iloc[-1]:.7g}."
        ))
