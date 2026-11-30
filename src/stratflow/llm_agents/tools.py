"""Application-owned tool adapters. YAML is only an allowlist, never executable code.

The LLM gets short, bounded summaries; original time series and PDFs are not
put into model messages. Proposals are saved under new IDs, never published.
"""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4
import json

from stratflow.config import AppConfig
from stratflow.db.base import DBStore
from stratflow.utils.paths import resolve_app_paths
from .contracts import AgentObservation

@dataclass(frozen=True)
class ToolContext:
    config: AppConfig
    store: DBStore
    run_id: str
    agent_id: str
    prompt: str
    parameters: Mapping[str, Any]

ToolHandler = Callable[[ToolContext], AgentObservation]

class AgentToolRegistry:
    def __init__(self):
        self._handlers: dict[str, ToolHandler] = {}
        self._descriptions: dict[str, str] = {}

    def register(self, name: str, description: str, handler: ToolHandler) -> None:
        if not name.isidentifier() or name in self._handlers or not callable(handler):
            raise ValueError(f'Duplicate/invalid agent tool: {name}')
        self._handlers[name] = handler
        self._descriptions[name] = description

    @property
    def names(self) -> set[str]:
        return set(self._handlers)

    def description(self, name: str) -> str:
        return self._descriptions[name]

    def execute(self, name: str, ctx: ToolContext, *, allowed: tuple[str,...]) -> AgentObservation:
        if name not in allowed:
            raise PermissionError(f'Agent {ctx.agent_id} cannot invoke {name}')
        return self._handlers[name](ctx)


def _required(ctx: ToolContext, name: str) -> str:
    value = str(ctx.parameters.get(name) or '').strip()
    if not value: raise ValueError(f'Tool requires parameter {name!r}')
    return value


def _series(ctx: ToolContext):
    series_id = _required(ctx, 'series_id')
    series = ctx.store.select_series(series_id)
    if series.empty: raise ValueError(f'No observations found for {series_id}')
    return series_id, series


def inspect_series_quality(ctx: ToolContext) -> AgentObservation:
    identifier, series = _series(ctx)
    valid = series.dropna()
    out = {
        'series_id':identifier, 'observations':len(series),
        'missing':int(series.isna().sum()),
        'missing_pct': round(float(series.isna().mean())*100,3),
        'first_timestamp':str(series.index.min()), 'last_timestamp':str(series.index.max()),
        'min':round(float(valid.min()),5) if len(valid) else None,
        'max':round(float(valid.max()),5) if len(valid) else None,
    }
    return AgentObservation('inspect_series_quality', json.dumps(out))


def detect_anomalies(ctx: ToolContext) -> AgentObservation:
    from stratflow.services.anomaly import create_anomaly_service
    identifier, series = _series(ctx)
    method = str(ctx.parameters.get('anomaly_method', 'statistical'))
    if method in {'rag','proxy_rag'} and not ctx.config.construction.rag_anomaly_enabled:
        raise ValueError('RAG anomaly detection disabled in this environment')
    if method == 'proxy_rag':
        raise ValueError('Supply proxy analysis using the existing proxy-RAG workflow')
    result = create_anomaly_service(method, ctx.config).analyze(series)
    # No raw data or per-tick prices are passed to the model.
    description = {'series_id':identifier, 'method':method,
                   'threshold':result.threshold, 'summary':result.summary}
    return AgentObservation('detect_anomalies', json.dumps(description, default=str)[:1700])


def propose_gap_fill(ctx: ToolContext) -> AgentObservation:
    from stratflow.gap_filling import create_gap_filler
    identifier, series = _series(ctx)
    method = str(ctx.parameters.get('gap_method', 'forward_fill'))
    settings = replace(ctx.config.gap_filling, method=method,
                       allow_lookahead=bool(ctx.parameters.get('allow_lookahead', False)))
    filler = create_gap_filler(settings)
    result = filler.fill(series)
    new_id = f'agent_proposal_{ctx.run_id[:14]}_{uuid4().hex[:8]}'
    ctx.store.insert_series(new_id, result.filled, replace=False)
    ctx.store.record_operation(new_id, 'agent_gap_proposal', {
        'run_id':ctx.run_id, 'source_series':identifier, 'method':method,
        'approved':False, 'causal':result.causal})
    return AgentObservation('propose_gap_fill', json.dumps({
        'proposal_series_id':new_id, 'source_series_id':identifier, 'method':method,
        'filled':result.n_filled, 'remaining_gaps':result.n_unresolved,
        'approved':False, 'causal':result.causal}))


def _rl_reconstruction(ctx: ToolContext, *, workflow: str) -> AgentObservation:
    """Apply a pre-trained frozen policy to a copy of a persisted time series.

    Never trains online, approves repairs or overwrites the source series.
    RAG anomaly features are optional and controlled by the feature builder.
    """
    if not ctx.config.construction.rl_enabled:
        raise ValueError('RL construction is disabled by the active profile')
    from stratflow.rl import FeatureBuilder, GapSelectionEnvironment, LinUCBPolicy
    from stratflow.rl.inference import construct_with_policy
    from stratflow.rl.features import FEATURE_NAMES
    identifier, series = _series(ctx)
    policy_path = Path(ctx.config.rl.policy_path).expanduser()
    if not policy_path.is_file():
        raise FileNotFoundError('No approved RL policy available in configured model path')
    policy = LinUCBPolicy.load(policy_path)
    anomaly_method = str(ctx.parameters.get('rl_anomaly_method') or
                         ctx.config.rl.anomaly_method)
    if anomaly_method in {'rag', 'proxy_rag'} and not ctx.config.construction.rag_anomaly_enabled:
        raise ValueError('RAG anomaly signals are disabled; use statistical or ML features')
    if anomaly_method == 'proxy_rag':
        raise ValueError('Proxy RAG requires a dedicated, aligned proxy input service')
    if policy.n_features != len(FEATURE_NAMES):
        raise ValueError('Saved RL policy feature schema does not match current version')
    env = GapSelectionEnvironment(ctx.config, retrospective=False)
    if set(policy.actions) != set(env.actions):
        raise ValueError('RL policy action mapping incompatible with causal construction')
    features = FeatureBuilder(ctx.config, anomaly_method=anomaly_method)
    output = construct_with_policy(series, policy, features, env)
    new_id = f'agent_rl_{ctx.run_id[:14]}_{uuid4().hex[:8]}'
    ctx.store.insert_series(new_id, output.series, replace=False)
    decisions = output.decisions
    unresolved = int(output.series.isna().sum())
    actions = (decisions['action'].value_counts().to_dict()
               if not decisions.empty and 'action' in decisions else {})
    ctx.store.record_operation(new_id,'agent_rl_proposal',{
        'run_id':ctx.run_id, 'source_series':identifier, 'policy_path':str(policy_path),
        'anomaly_method':anomaly_method, 'approved':False, 'causal':True,
        'actions':actions, 'task':workflow})
    return AgentObservation('propose_rl_'+workflow, json.dumps({
        'proposal_series_id':new_id, 'original_series_id':identifier,
        'policy_type':'LinUCB', 'anomaly_method':anomaly_method,
        'gap_decisions':int(len(decisions)), 'action_counts':actions,
        'remaining_gaps':unresolved,'approved':False,
        'requires_human_review':True,'workflow':workflow},default=str))


def inspect_rl_policy(ctx: ToolContext) -> AgentObservation:
    """Read-only policy metadata: never load arbitrary paths from an LLM."""
    from stratflow.rl.policy import LinUCBPolicy
    location = Path(ctx.config.rl.policy_path).expanduser()
    if not location.is_file():
        return AgentObservation('inspect_rl_policy',
            json.dumps({'available':False,'policy_configured':True}))
    policy = LinUCBPolicy.load(location)
    return AgentObservation('inspect_rl_policy',json.dumps({
        'available':True,'algorithm':'LinUCB','actions':list(policy.actions),
        'training_counts':policy.counts,'n_features':policy.n_features,
        'alpha':policy.alpha, 'policy_name':location.name}))


def plot_time_series(ctx: ToolContext) -> AgentObservation:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    identifier, series = _series(ctx)
    root = resolve_app_paths(create=True).reports / 'agents' / ctx.run_id
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f'time_series_{uuid4().hex[:10]}.png'
    fig, ax = plt.subplots(figsize=(9,3.2))
    ax.plot(series.index, series.values, label=identifier, linewidth=1.4)
    ax.set_title(f'Financial time series — {identifier}')
    ax.set_ylabel('Observed value'); ax.legend(); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(destination, dpi=140); plt.close(fig)
    artifact_id = uuid4().hex
    ctx.store.add_agent_artifact(artifact_id, ctx.run_id, ctx.agent_id, 'chart',
                                 str(destination), {'series_id':identifier})
    return AgentObservation('plot_time_series', f'Chart saved for {identifier}',
                             artifact_ids=(artifact_id,))


def _tickers(ctx: ToolContext) -> tuple[str, ...]:
    supplied = ctx.parameters.get('tickers') or ctx.parameters.get('ticker')
    if isinstance(supplied, str):
        import re
        supplied = re.split(r'[,;\s]+', supplied.strip())
    values = tuple(str(x).strip().upper() for x in (supplied or []) if str(x).strip())
    if not values or len(values)>30 or any(not item.replace('.','').replace('-','').isalnum() for item in values):
        raise ValueError('Supply 1–30 valid tickers; arbitrary provider queries are prohibited')
    return values


def _market(ctx: ToolContext, action: str, *, chart: bool = False) -> AgentObservation:
    from stratflow.market_data import create_market_data_provider
    provider = str(ctx.parameters.get('provider') or ctx.config.market_data.provider)
    tickers = _tickers(ctx)
    with create_market_data_provider(ctx.config.market_data, ctx.config.database,
                                     provider=provider) as service:
        if action == 'latest': data = service.latest(tickers)
        elif action == 'fundamentals': data = service.fundamentals(tickers)
        else:
            data = service.historical(tickers,
                    start=ctx.parameters.get('start_date'),
                    end=ctx.parameters.get('end_date'),
                    interval=ctx.parameters.get('interval','1d'))
    # Market series stay outside LLM prompt; send bounded provider-labelled summary.
    frame = data.frame
    report = {'provider':data.provider, 'action':action, 'tickers':tickers,
              'rows':len(frame), 'columns':list(frame.columns)[:20],
              'warnings':data.warnings}
    if 'close' in frame.columns and 'ticker' in frame.columns:
        report['latest_by_ticker'] = {str(name):float(sub['close'].dropna().iloc[-1])
            for name, sub in frame.groupby('ticker') if not sub['close'].dropna().empty}
    elif not frame.empty:
        report['rows_omitted_from_llm_context'] = True
    artifacts = []
    if chart:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if not {'timestamp','close','ticker'}.issubset(frame.columns):
            raise ValueError('Historical chart requires timestamp, ticker, close columns')
        destination = resolve_app_paths(create=True).reports / 'agents' / ctx.run_id
        destination.mkdir(parents=True, exist_ok=True)
        filepath = destination / f'market_history_{uuid4().hex[:10]}.png'
        fig, ax = plt.subplots(figsize=(9,3.5))
        for name, group in frame.groupby('ticker'):
            ax.plot(group['timestamp'], group['close'], label=name)
        ax.legend(); ax.grid(alpha=.2); ax.set_title(f'Market prices — {provider}')
        fig.tight_layout(); fig.savefig(filepath,dpi=140);plt.close(fig)
        artifact_id = uuid4().hex
        ctx.store.add_agent_artifact(artifact_id,ctx.run_id,ctx.agent_id,'chart',
                                    str(filepath), {'provider':provider,'tickers':tickers})
        artifacts.append(artifact_id)
    return AgentObservation('plot_market_history' if chart else f'get_market_{action}',
                             json.dumps(report, default=str)[:1700], tuple(artifacts))


def _rag(ctx: ToolContext, *, compare: bool = False) -> AgentObservation:
    from stratflow.processor.index import create_document_index
    from stratflow.clients import create_embedding_client
    from stratflow.agents.tools import ResearchTools
    embedding = create_embedding_client(ctx.config.embedding)
    index = create_document_index(ctx.config.rag)
    tools = ResearchTools(ctx.config, index=index, embeddings=embedding, tool_services=())
    try:
        res = tools.execute('compare_documents' if compare else 'search_documents',
            prompt=ctx.prompt, document_ids=ctx.parameters.get('document_ids'),
            document_types=ctx.parameters.get('document_types'),
            reference_document_id=ctx.parameters.get('reference_document_id'))
        citations = tuple(hit.citation for hit in res.sources)
        # Cite and cap snippets. External documents are untrusted observations.
        text = res.text[:1700]
        return AgentObservation('compare_reference_documents' if compare else 'query_local_rag',
                                text, references=citations[:10])
    finally:
        close = getattr(index,'close',None)
        if callable(close): close()


def list_indexed_documents(ctx: ToolContext) -> AgentObservation:
    from stratflow.processor.index import create_document_index
    index=create_document_index(ctx.config.rag)
    try:
        docs=index.list_documents(scope='main',document_types=ctx.parameters.get('document_types'))
        return AgentObservation('list_indexed_documents', json.dumps([
            {'id':d.get('id'), 'name':d.get('name'), 'type':d.get('document_type')}
            for d in docs[:50]])[:1700])
    finally:
        close=getattr(index,'close',None)
        if callable(close):close()


def inspect_construction_run(ctx: ToolContext) -> AgentObservation:
    """Read a construction run's quality summaries, stage and approved IDs.

    This reads no price vectors into LLM context. Access to SQLite is confined
    to a trusted tool adapter; YAML may only allowlist the tool by its name.
    """
    run_id = _required(ctx, "construction_run_id")
    run = ctx.store.get_construction_run(run_id)
    state = run["state"]
    payload = {
        "run_id": run_id, "asset": run["asset"], "stage": run["stage"],
        "workflow_mode": state.get("workflow_mode"),
        "source_quality": [
            {"source": c["source"], "missing_rate": c["quality"].get("missing_rate"),
             "anomaly_rate": c["quality"].get("anomaly_rate"),
             "quality_score": c["quality"].get("quality_score")}
            for c in run["candidates"][:30]
        ],
        "selected_sources": state.get("selected_sources", []),
        "method": state.get("gap_method"),
        "comparison": {key: state.get("comparison", {}).get(key)
                       for key in ("missing_before", "missing_after", "filled",
                                   "observed_values_changed")},
    }
    return AgentObservation("inspect_construction_run", json.dumps(payload, default=str)[:2400])


def list_construction_actions(ctx: ToolContext) -> AgentObservation:
    """Read current allowed graph actions; no stage changes or approvals."""
    run = ctx.store.get_construction_run(_required(ctx, "construction_run_id"))
    mapping = {
        "awaiting_source_selection": ["inspect_quality", "advise_source", "approve_sources"],
        "awaiting_gap_fill": ["advise_gap", "attach_proxy", "build_candidate"],
        "awaiting_final_approval": ["inspect_comparison", "review_final"],
        "approved": ["inspect_approved", "export_report"],
    }
    return AgentObservation("list_construction_actions", json.dumps({
        "stage": run["stage"], "actions": mapping.get(run["stage"], []),
        "human_approval_required": run["stage"] in {
            "awaiting_source_selection", "awaiting_final_approval"},
        "execution_engine": "langgraph", "agent_can_approve": False,
    }))


def default_tool_registry() -> AgentToolRegistry:
    registry=AgentToolRegistry()
    for name, description, handler in [
        ('inspect_series_quality','Describe missingness, coverage, and ranges for a stored series',inspect_series_quality),
        ('detect_anomalies','Score a stored series using statistical/ML/optional RAG detector',detect_anomalies),
        ('propose_gap_fill','Save an unapproved candidate repair as a new series ID',propose_gap_fill),
        ('plot_time_series','Save a real PNG chart of a stored series',plot_time_series),
        ('get_market_latest','Read latest available provider prices',lambda c:_market(c,'latest')),
        ('get_market_history','Read historical provider prices',lambda c:_market(c,'historical')),
        ('get_market_fundamentals','Read company fundamentals',lambda c:_market(c,'fundamentals')),
        ('plot_market_history','Save real market-history PNG',lambda c:_market(c,'historical',chart=True)),
        ('query_local_rag','Search document passages using the configured two-stage RAG index',_rag),
        ('compare_reference_documents','Compare separate reference with indexed research',lambda c:_rag(c,compare=True)),
        ('list_indexed_documents','Read names and types of indexed documents',list_indexed_documents),
        ('propose_rl_construction','Apply frozen RL policy to propose a constructed series',lambda c:_rl_reconstruction(c,workflow='construction')),
        ('propose_rl_gap_fill','Use frozen RL policy to choose causal gap-fill methods',lambda c:_rl_reconstruction(c,workflow='gap_fill')),
        ('inspect_rl_policy','Inspect approved trained policy metadata without training',inspect_rl_policy),
        ('inspect_construction_run','Read stored construction QA by run ID; no price vectors',inspect_construction_run),
        ('list_construction_actions','List current human-gated LangGraph actions without taking any',list_construction_actions),
    ]:
        registry.register(name, description, handler)
    return registry
