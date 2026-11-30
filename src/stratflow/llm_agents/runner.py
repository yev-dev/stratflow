"""Trusted, pluggable agent execution strategy selected by a declarative YAML ID.

Agent instances do not own state; LangGraph/DBStore own the durable run. YAML
cannot load Python modules or change the allowed tool catalogue.
"""
from abc import ABC, abstractmethod
from typing import Any

from .contracts import AgentDefinition
from .tools import ToolContext

class BaseAgent(ABC):
    @abstractmethod
    def execute(self, spec: AgentDefinition, ctx: ToolContext,
                handoff: list[dict[str, Any]], service: Any, *, llm_enabled: bool):
        """Return (observations, artifact_ids), referencing durable records."""

class ToolReActAgent(BaseAgent):
    def execute(self, spec, ctx, handoff, service, *, llm_enabled):
        return service._reasoned_tools(spec, ctx, handoff, llm_enabled=llm_enabled)

class RLPolicyAgent(BaseAgent):
    """Calls a *frozen* policy through approved tools. Does not train or approve."""
    def execute(self, spec, ctx, handoff, service, *, llm_enabled):
        if not service.config.construction.rl_enabled:
            raise ValueError('RL construction is disabled by environment configuration')
        # The trained policy is used by the trusted tool adapter. An LLM may
        # explain the proposal but cannot choose unrestricted repair actions.
        return service._reasoned_tools(spec, ctx, handoff, llm_enabled=False)

class AgentFactory:
    _implementations = {'tool_react': ToolReActAgent, 'rl_policy': RLPolicyAgent}

    @classmethod
    def register(cls, implementation_id: str, implementation: type[BaseAgent]) -> None:
        """Register a trusted implementation in Python; never from YAML imports."""
        if (not implementation_id.isidentifier() or
                implementation_id in cls._implementations or
                not isinstance(implementation, type) or
                not issubclass(implementation, BaseAgent)):
            raise ValueError('Invalid or already registered agent implementation')
        cls._implementations[implementation_id] = implementation

    @classmethod
    def create(cls, spec: AgentDefinition) -> BaseAgent:
        try:
            return cls._implementations[spec.implementation]()
        except KeyError as exc:
            raise ValueError('Unregistered agent implementation') from exc
