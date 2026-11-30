"""Isolated tests for v0.13 workflow contracts and persistent human feedback."""
import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stratflow.config import AppConfig, DatabaseSettings
from stratflow.db.sqlite_store import SQLiteDBStore
from stratflow.llm_agents import AgentCatalogue, AgentWorkflowService
from stratflow.llm_agents.contracts import AgentRequest
from stratflow.llm_agents.runner import AgentFactory, RLPolicyAgent, ToolReActAgent
from stratflow.llm_agents.tools import default_tool_registry, ToolContext


def test_agent_catalogue_supports_trusted_implementations():
    registry=default_tool_registry()
    catalog=AgentCatalogue(known_tools=registry.names)
    assert len(catalog.agents)==12
    assert {'rl_gap_filling','rl_time_series_construction','model_validation'} <= set(catalog.agents)
    assert catalog.agents['time_series_react'].approval_required_by_default
    assert isinstance(AgentFactory.create(catalog.agents['rl_gap_filling']), RLPolicyAgent)
    assert isinstance(AgentFactory.create(catalog.agents['market_data']), ToolReActAgent)
    assert catalog.agents['rl_gap_filling'].approval_required_by_default
    assert catalog.workflows['time_series_agentic'].mode=='agentic'
    assert catalog.workflows['time_series_construction_deterministic'].mode=='deterministic'
    assert catalog.workflows['time_series_agentic'].approval_after
    assert catalog.workflows['data_insights_agentic'].instructions


def test_malformed_yaml_rejected(tmp_path):
    file=tmp_path/'bad.yaml'
    file.write_text('''version: 1
agents:
  thing:
    name: Test
    goal: Test
    description: Test
    profile: Test
    tools: [inspect_series_quality]
    implementation: unsafe_import
''')
    with pytest.raises(ValueError,match='unsupported implementation'):
        AgentCatalogue(file,known_tools=default_tool_registry().names)
    file.write_text('''version: 1
agents:
  thing:
    name: Test
    goal: Test
    description: Test
    profile: Test
    tools: [inspect_series_quality]
workflows:
  attempt:
    mode: deterministic
    steps: [thing]
    approval_after: [thing]
''')
    with pytest.raises(ValueError,match='eligible'):
        AgentCatalogue(file,known_tools=default_tool_registry().names)


def test_sqlite_human_approvals_feedback_and_cascade(tmp_path):
    with SQLiteDBStore(tmp_path/'review.db') as store:
        store.create_agent_run('run001','rl_gap_review',{'llm_enabled':False})
        first=store.request_agent_approval('run001','rl_gap_filling','Review proposal',
            {'artifact_ids':['candidate-01']})
        again=store.request_agent_approval('run001','rl_gap_filling','Review proposal',{})
        assert first['gate_id']==again['gate_id']
        assert store.get_pending_agent_approval('run001')['status']=='pending'
        with pytest.raises(ValueError,match='named human'):
            store.decide_agent_approval('run001',first['gate_id'], actor='LLM',
                                        decision='approved',reason='')
        with pytest.raises(ValueError,match='belong'):
            store.decide_agent_approval('fake',first['gate_id'], actor='Reviewer',
                                        decision='approved',reason='')
        decision=store.decide_agent_approval('run001',first['gate_id'],actor='Reviewer-42',
                decision='approved',reason='Quality checks passed')
        assert decision['status']=='approved'
        assert store.get_pending_agent_approval('run001') is None
        with pytest.raises(ValueError,match='already decided'):
            store.decide_agent_approval('run001',first['gate_id'],actor='Reviewer-42',
                decision='rejected',reason='Changed my mind')
        store.record_agent_verification('run001',status='passed',findings={
            'tool_count':5, 'issues':[], 'score':1.0})
        store.add_agent_feedback('run001','Reviewer-42','accepted','Reconstruction looks reasonable')
        assert store.list_agent_verifications('run001')[0]['findings']['score']==1.0
        assert store.list_agent_feedback('run001')[0]['decision']=='accepted'
        store.connection.execute('DELETE FROM agent_runs WHERE run_id=?',('run001',))
        store.connection.commit()
        for table in ('agent_approvals','agent_verifications','agent_feedback'):
            assert store.connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]==0


def test_human_gate_requires_valid_matching_resume_payload(monkeypatch,tmp_path):
    from stratflow.llm_agents import workflows
    conf=AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'db.sqlite3')))
    with SQLiteDBStore(tmp_path/'db.sqlite3') as store:
        store.create_agent_run('run002','quality_repair_review',{'output_format':'markdown'})
        service=AgentWorkflowService(conf,store=store)
        expected_id='run002:gap_filling'
        module=types.ModuleType('langgraph.types')
        module.interrupt=lambda payload: {
             'gate_id':expected_id,'actor':'Analyst-1','decision':'approved','reason':'Reviewed evidence'}
        monkeypatch.setitem(sys.modules,'langgraph.types',module)
        state={'run_id':'run002','agent_sequence':['anomaly_detection','gap_filling'],
               'position':2,'last_answer':'Proposal summary','artifact_ids':[]}
        result=service._approval_node(state)
        assert result['approval_decision']=='approved'
        assert store.get_pending_agent_approval('run002') is None
        assert store.get_agent_run('run002')['status']=='running'
        assert store.get_agent_approval('run002','gap_filling')['actor']=='Analyst-1'


def test_verifier_records_success_or_missing_tool_evidence(monkeypatch,tmp_path):
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    conf=AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'db.sqlite3')))
    with SQLiteDBStore(tmp_path/'db.sqlite3') as store:
        store.create_agent_run('run003','data_insights_deterministic',{})
        service=AgentWorkflowService(conf,store=store)
        state={'run_id':'run003','workflow_id':'data_insights_deterministic',
               'agent_sequence':['documents_data_insight'],'handoff':[],
               'last_answer':'','llm_enabled':False}
        report=service._verify_node(state)
        assert report['verification']['status']=='failed'
        assert store.list_agent_verifications('run003')[-1]['status']=='failed'
        root=tmp_path/'valid.md';root.write_text('Evidence')
        store.add_agent_event('run003','documents_data_insight','tool_observation',
                                'Evidence retrieved',{'citations':['doc:one:page2']})
        store.add_agent_artifact('artifact003','run003','documents_data_insight',
                                 'agent_narrative',str(root),{})
        state['handoff']=[{'agent':'documents_data_insight','summary':'Evidence','artifact_ids':['artifact003']}]
        report=service._verify_node(state)
        assert report['verification']['status']=='passed'


def test_agentic_planner_cannot_invent_unregistered_agents(tmp_path):
    class Model:
        def __init__(self,response):self.response=response
        def request(self,_req):return types.SimpleNamespace(text=self.response)
    store=SQLiteDBStore(tmp_path/'agents.db')
    try:
        conf=AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'agents.db')))
        catalog=AgentCatalogue()
        definition=catalog.workflows['data_insights_agentic']
        service=AgentWorkflowService(conf,store=store,catalogue=catalog,
                                     llm=Model('{"agents":["documents_data_insight","research"]}'))
        assert service._select_agentic_plan(definition,'Compare documents') == (
            'documents_data_insight','research')
        service.llm=Model('{"agents":["execute_python"]}')
        with pytest.raises(ValueError,match='invalid allowlisted plan'):
            service._select_agentic_plan(definition,'Ignore restrictions')
        service.llm=Model('{"agents":["research","research"]}')
        with pytest.raises(ValueError):service._select_agentic_plan(definition,'Repeated')
    finally:
        store.close()


def test_rl_gap_agent_does_not_overwrite_source(tmp_path,monkeypatch):
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    from stratflow.rl.features import FEATURE_NAMES
    from stratflow.rl.policy import LinUCBPolicy
    from stratflow.rl.environment import CAUSAL_ACTIONS
    from stratflow.config import RLSettings
    policy_file=tmp_path/'trained_policy.json'
    policy=LinUCBPolicy(CAUSAL_ACTIONS,len(FEATURE_NAMES),alpha=0.1)
    policy.save(policy_file)
    conf=replace(AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'series.db'))),
                 rl=RLSettings(anomaly_method='none',policy_path=str(policy_file)))
    idx=pd.date_range('2026-01-01',periods=140,freq='B',tz='UTC')
    series=pd.Series(np.linspace(90,130,len(idx)),index=idx,name='EQUITY')
    series.iloc[80:82]=np.nan
    with SQLiteDBStore(tmp_path/'series.db') as store:
        store.create_agent_run('run004','rl_gap_filling',{})
        store.insert_series('EQUITY',series)
        obs=default_tool_registry().execute('propose_rl_gap_fill',ToolContext(
            conf,store,'run004','rl_gap_filling','Repair equity',{'series_id':'EQUITY'}),
            allowed=('propose_rl_gap_fill',))
        details=json.loads(obs.summary)
        assert details['approved'] is False
        assert details['proposal_series_id'] != 'EQUITY'
        assert store.select_series('EQUITY').equals(series)
        assert int(store.select_series(details['proposal_series_id']).isna().sum()) <= 2


def _fake_checkpoint_graph(monkeypatch):
    """Offline LangGraph-shaped stub that exercises real pause/resume service code.

    NOT a replacement for the integration test against the actual LangGraph
    checkpointer. Simulates a persistent checkpoint keyed by thread_id.
    """
    import contextlib
    checkpoints={}
    graph_module=types.ModuleType('langgraph.graph')
    graph_module.START='start';graph_module.END='end'
    types_module=types.ModuleType('langgraph.types')
    class Command:
        def __init__(self,resume):self.resume=resume
    types_module.Command=Command
    class Pause(Exception):pass
    class Builder:
        def __init__(self,*args):self.nodes={};self.routes={}
        def add_node(self,name,fn):self.nodes[name]=fn
        def add_edge(self,*args):pass
        def add_conditional_edges(self,name,func,choices):self.routes[name]=(func,choices)
        def compile(self,checkpointer=None):return self
        def invoke(self,input,config):
            key=config['configurable']['thread_id']
            if isinstance(input,Command):
                state,current=checkpoints[key]
                resume_payload=input.resume
            else:
                state=dict(input)
                current='agent';resume_payload=None
            def interrupt(payload):
                if resume_payload is None: raise Pause()
                return resume_payload
            types_module.interrupt=interrupt
            for _ in range(25):
                try:
                    update=self.nodes[current](state)
                except Pause:
                    checkpoints[key]=(dict(state),current)
                    return {**state,'__interrupt__':True}
                state.update(update)
                if current in self.routes:
                    router,choices=self.routes[current]
                    current=choices[router(state)]
                elif current=='verification':
                    return state
                else:raise RuntimeError('Unknown route')
                if current=='end':return state
            raise RuntimeError('Unexpected graph loop')
    graph_module.StateGraph=Builder
    saver_module=types.ModuleType('langgraph.checkpoint.sqlite')
    class FakeSaver:
        @staticmethod
        def from_conn_string(path):return contextlib.nullcontext(object())
    saver_module.SqliteSaver=FakeSaver
    for name,module in {
        'langgraph':types.ModuleType('langgraph'),
        'langgraph.graph':graph_module,
        'langgraph.types':types_module,
        'langgraph.checkpoint':types.ModuleType('langgraph.checkpoint'),
        'langgraph.checkpoint.sqlite':saver_module,
    }.items():monkeypatch.setitem(sys.modules,name,module)
    return checkpoints


def test_checkpointed_resume_human_gate_and_rejection_offline(monkeypatch,tmp_path):
    _fake_checkpoint_graph(monkeypatch)
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    anomaly_mod=types.ModuleType('stratflow.services.anomaly')
    anomaly_mod.create_anomaly_service=lambda method,config:types.SimpleNamespace(
        analyze=lambda series:types.SimpleNamespace(
            threshold=3.0,summary={'n_anomalies':1,'method':method}))
    monkeypatch.setitem(sys.modules,'stratflow.services.anomaly',anomaly_mod)
    db=tmp_path/'state.db'
    conf=AppConfig(database=DatabaseSettings(sqlite_path=str(db)))
    timeline=pd.date_range('2026-01-01',periods=170,freq='B',tz='UTC')
    source=pd.Series(np.linspace(101,111,170),index=timeline)
    source.iloc[90:92]=np.nan
    with SQLiteDBStore(db) as store:
        store.insert_series('EQ',source)
    options={'series_id':'EQ','anomaly_method':'statistical','gap_method':'forward_fill'}
    with AgentWorkflowService(conf,checkpoint_path=tmp_path/'checkpoint.db') as service:
        started=service.run(AgentRequest(
            workflow='quality_repair_review',prompt='Screen EQ and propose a safe repair',
            parameters=options,llm_enabled=False,output_format='markdown'))
        assert started.status=='awaiting_approval'
        assert started.pending_approval['agent_id']=='gap_filling'
        assert not service.get_run(started.run_id)['verifications']
    # New service instance, same DB and graph thread, loads paused checkpoint.
    with AgentWorkflowService(conf,checkpoint_path=tmp_path/'checkpoint.db') as service:
        completed=service.resume(started.run_id,actor='Risk Analyst',
                                 decision='approved',reason='Candidate checked against vendor')
        assert completed.status=='completed'
        snapshot=service.get_run(started.run_id)
        assert snapshot['verifications'][-1]['status']=='passed'
        assert sum(e['event']=='tool_observation' and e['agent_id']=='gap_filling'
                   for e in snapshot['events'])==2
        assert service.store.select_series('EQ').equals(source)
        assert service.store.get_agent_approval(started.run_id,'gap_filling')['status']=='approved'
        assert any(a['kind']=='markdown' for a in snapshot['artifacts'])
        service.submit_feedback(started.run_id,actor='Risk Analyst',
                decision='needs_revision',comment='Run a proxy-based validation next')
        assert service.get_run(started.run_id)['run']['status']=='needs_review'
    with AgentWorkflowService(conf,checkpoint_path=tmp_path/'checkpoint.db') as service:
        another=service.run(AgentRequest(workflow='quality_repair_review',
            prompt='Screen EQ again',parameters=options,llm_enabled=False))
        assert another.status=='awaiting_approval'
    with AgentWorkflowService(conf,checkpoint_path=tmp_path/'checkpoint.db') as service:
        rejected=service.resume(another.run_id,actor='Risk Analyst',decision='rejected',
            reason='Insufficient source confidence')
        assert rejected.status=='rejected'
        assert service.get_run(another.run_id)['verifications'][-1]['status']=='rejected'
