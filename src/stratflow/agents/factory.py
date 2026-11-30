"""Factory for trusted, injectable LangGraph tool-service providers."""

from collections.abc import Callable, Iterable

from stratflow.config import AppConfig

from .contracts import ResearchToolService
from .market_tools import MarketDataToolService

ToolServiceBuilder = Callable[[AppConfig], ResearchToolService]

_TOOL_SERVICES: dict[str, ToolServiceBuilder] = {
    "market_data": MarketDataToolService,
}


def register_tool_service(name: str, builder: ToolServiceBuilder) -> None:
    """Register a trusted service at startup; never accept user-supplied module paths."""
    if not name or not name.isidentifier() or name in _TOOL_SERVICES:
        raise ValueError("Tool-service registration name must be new and identifier-like")
    if not callable(builder):
        raise TypeError("Tool-service builder must be callable")
    _TOOL_SERVICES[name] = builder


def create_tool_services(config: AppConfig,
                         *, extra: Iterable[ResearchToolService] = ()) -> tuple[ResearchToolService, ...]:
    return tuple(builder(config) for builder in _TOOL_SERVICES.values()) + tuple(extra)
