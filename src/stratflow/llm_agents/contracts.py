"""Typed, compact contracts for orchestration. Large observations stay in DB/artifacts."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, TypedDict

OutputFormat = Literal['markdown', 'html', 'docx', 'pdf', 'email_draft']

@dataclass(frozen=True)
class AgentDefinition:
    id: str
    name: str
    goal: str
    description: str
    profile: str
    tools: tuple[str, ...]
    default_tools: tuple[str, ...]
    outputs: tuple[str, ...]
    implementation: str = 'tool_react'
    hitl_eligible: bool = False
    approval_required_by_default: bool = False

@dataclass(frozen=True)
class WorkflowDefinition:
    id: str
    description: str
    steps: tuple[str, ...]
    mode: str = 'deterministic'
    candidates: tuple[str, ...] = ()
    approval_after: tuple[str, ...] = ()
    max_agents: int = 6
    goal: str = ''
    instructions: str = ''
    llm_verify: bool = False
    required_predecessors: dict[str, tuple[str, ...]] = field(default_factory=dict)

@dataclass(frozen=True)
class AgentRequest:
    prompt: str
    agent: str | None = None
    workflow: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    llm_enabled: bool | None = None
    output_format: OutputFormat = 'markdown'
    def __post_init__(self):
        if not self.prompt.strip() or len(self.prompt) > 20000:
            raise ValueError('Prompt must contain 1 to 20000 characters')
        if (self.agent is None) == (self.workflow is None):
            raise ValueError('Select exactly one agent or workflow')

@dataclass(frozen=True)
class AgentObservation:
    tool: str
    summary: str
    artifact_ids: tuple[str, ...] = ()
    references: tuple[str, ...] = ()

@dataclass(frozen=True)
class AgentResult:
    run_id: str
    status: str
    answer: str
    artifact_ids: tuple[str, ...] = ()
    steps: tuple[dict[str, Any], ...] = ()
    pending_approval: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None

class AgentGraphState(TypedDict, total=False):
    run_id: str
    prompt: str
    parameters: dict[str, Any]
    agent_sequence: list[str]
    position: int
    handoff: list[dict[str, Any]]
    artifact_ids: list[str]
    last_answer: str
    llm_enabled: bool
    output_format: str
    workflow_id: str
    workflow_mode: str
    approval_decision: str
    verification: dict[str, Any]
    planned: bool
