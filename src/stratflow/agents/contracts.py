"""Extension API for trusted, read-only LangGraph tool services."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from stratflow.market_data.base import MarketChart, MarketDataQuery, MarketDataResult
from stratflow.processor.index import SourceHit


@dataclass(frozen=True)
class ToolInvocation:
    prompt: str
    document_ids: list[str] | None = None
    document_types: list[str] | None = None
    reference_document_id: str | None = None
    series_id: str | None = None
    market_query: MarketDataQuery | None = None


@dataclass(frozen=True)
class ToolExecution:
    name: str
    text: str
    sources: tuple[SourceHit, ...] = ()
    market_data: MarketDataResult | None = None
    chart: MarketChart | None = None


class ResearchToolService(ABC):
    """Implement and inject this interface to expose additional LLM-safe tools.

    Services are explicitly registered at process startup. The LLM only
    chooses allowlisted names; tool arguments are validated by application code.
    """

    descriptions: ClassVar[dict[str, str]] = {}
    processors: ClassVar[tuple[str, ...]] = ("data_insights",)

    @abstractmethod
    def execute(self, name: str, invocation: ToolInvocation) -> ToolExecution: ...
