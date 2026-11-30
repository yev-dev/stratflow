"""Validated declarative agent library. Tool implementations are never imported from YAML."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import yaml
from .contracts import AgentDefinition, WorkflowDefinition
from .runner import AgentFactory

from stratflow.config import DEFAULT_LLM_CONFIG_DIR

DEFAULT_CATALOGUE = DEFAULT_LLM_CONFIG_DIR / "agents.yaml"
ALLOWED_FORMATS = {'markdown', 'html', 'docx', 'pdf', 'email_draft'}
ALLOWED_WORKFLOW_MODES = {'deterministic', 'agentic'}

class AgentCatalogue:
    def __init__(self, path: str | Path | None = None, *, known_tools: set[str] | None = None):
        self.path = Path(path or DEFAULT_CATALOGUE)
        values = yaml.safe_load(self.path.read_text(encoding='utf-8'))
        if not isinstance(values, dict) or values.get('version') != 1:
            raise ValueError('Agent catalogue version must be 1')
        self.settings = dict(values.get('settings') or {})
        if int(self.settings.get('max_react_steps', 3)) not in range(1, 9):
            raise ValueError('max_react_steps must be 1..8')
        self.agents = {}
        for identifier, value in (values.get('agents') or {}).items():
            if not isinstance(identifier, str) or not identifier.isidentifier():
                raise ValueError(f'Invalid agent ID: {identifier!r}')
            if not isinstance(value, dict):
                raise ValueError(f'Missing agent definition: {identifier}')
            required = ('name', 'goal', 'description', 'profile', 'tools')
            if any(not value.get(key) for key in required):
                raise ValueError(f'Incomplete agent definition: {identifier}')
            tools = tuple(value['tools'])
            defaults = tuple(value.get('default_tools') or ())
            outputs = tuple(value.get('outputs') or ('markdown',))
            if len(tools) != len(set(tools)) or not set(defaults).issubset(tools):
                raise ValueError(f'Duplicate or disallowed default tool for {identifier}')
            if known_tools is not None and not set(tools).issubset(known_tools):
                raise ValueError(f'{identifier}: unknown tools {sorted(set(tools)-known_tools)}')
            if not set(outputs).issubset(ALLOWED_FORMATS):
                raise ValueError(f'{identifier}: unsupported output format')
            implementation = value.get('implementation', 'tool_react')
            if implementation not in AgentFactory._implementations:
                raise ValueError(f'{identifier}: unsupported implementation {implementation}')
            hitl = value.get('human_in_loop') or {}
            if not isinstance(hitl, dict):
                raise ValueError(f'{identifier}: invalid human_in_loop configuration')
            required = bool(hitl.get('default_required', False))
            eligible = bool(hitl.get('eligible', False))
            if required and not eligible:
                raise ValueError(f'{identifier}: default approval requires eligibility')
            self.agents[identifier] = AgentDefinition(
                id=identifier, name=value['name'], goal=value['goal'],
                description=value['description'], profile=value['profile'],
                tools=tools, default_tools=defaults, outputs=outputs,
                implementation=implementation, hitl_eligible=eligible,
                approval_required_by_default=required)
        self.workflows = {}
        for identifier, value in (values.get('workflows') or {}).items():
            if not isinstance(value, dict):
                raise ValueError(f'Invalid workflow definition: {identifier}')
            mode = value.get('mode', 'deterministic')
            if mode not in ALLOWED_WORKFLOW_MODES:
                raise ValueError(f'{identifier}: unknown workflow mode')
            steps = tuple(value.get('steps') or ())
            candidates = tuple(value.get('candidates') or steps)
            if not candidates or any(name not in self.agents for name in candidates):
                raise ValueError(f'Invalid workflow candidates: {identifier}')
            if mode == 'deterministic' and (not steps or any(name not in self.agents for name in steps)):
                raise ValueError(f'Invalid workflow steps: {identifier}')
            if mode == 'agentic' and any(name not in candidates for name in steps):
                raise ValueError(f'{identifier}: default steps must be agent candidates')
            if len(steps) > 12 or len(candidates) > 16:
                raise ValueError('Workflow cannot exceed agent limits')
            approval_after = tuple(value.get('approval_after') or ())
            if len(approval_after) != len(set(approval_after)):
                raise ValueError(f'{identifier}: duplicate approval gates')
            for agent_id in approval_after:
                if mode == 'deterministic' and steps.count(agent_id) != 1:
                    raise ValueError(f'{identifier}: approval-gated agent may occur once')
                if agent_id not in candidates or not self.agents[agent_id].hitl_eligible:
                    raise ValueError(f'{identifier}: approval agent must be eligible candidate')
            requirements = value.get('required_predecessors') or {}
            if not isinstance(requirements,dict):
                raise ValueError(f'{identifier}: invalid predecessor rules')
            predecessors = {}
            for target, dependencies in requirements.items():
                if (target not in candidates or not isinstance(dependencies,list)
                        or any(item not in candidates or item == target for item in dependencies)):
                    raise ValueError(f'{identifier}: invalid required predecessor')
                predecessors[target] = tuple(dependencies)
            maximum = int(value.get('max_agents', 6))
            if maximum not in range(1, 13):
                raise ValueError('max_agents must be 1..12')
            if mode == 'deterministic' and len(steps) > maximum:
                maximum = len(steps)
            self.workflows[identifier] = WorkflowDefinition(identifier,
                value.get('description', ''), steps, mode=mode,
                candidates=candidates, approval_after=approval_after,
                max_agents=maximum,
                goal=str(value.get('goal',''))[:1000],
                instructions=str(value.get('instructions',''))[:3000],
                llm_verify=bool(value.get('llm_verify', False)),
                required_predecessors=predecessors)
        if not self.agents:
            raise ValueError('Agent catalogue is empty')

    def sequence(self, *, agent: str | None, workflow: str | None) -> tuple[str, ...]:
        if agent:
            if agent not in self.agents: raise ValueError(f'Unknown agent: {agent}')
            return (agent,)
        if workflow not in self.workflows: raise ValueError(f'Unknown workflow: {workflow}')
        spec = self.workflows[workflow]
        return spec.steps if spec.mode == 'deterministic' else (spec.steps or spec.candidates[:spec.max_agents])
