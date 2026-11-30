"""Offline contract and orchestration tests; external LangGraph/Ollama not required."""
import contextlib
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
from stratflow.llm_agents import (AgentCatalogue, AgentRequest, AgentToolRegistry,
                               AgentWorkflowService, ToolContext,
                               default_tool_registry)
from stratflow.llm_agents.workflows import _validated_params, _parse_action


def test_catalogue_and_permissions(tmp_path):
    registry=default_tool_registry()
    catalogue=AgentCatalogue(known_tools=registry.names)
    assert len(catalogue.agents)>=11
    assert catalogue.workflows['quality_then_repair'].steps == (
        'anomaly_detection','gap_filling')
    assert 'query_local_rag' not in catalogue.agents['gap_filling'].tools
    assert 'propose_gap_fill' not in catalogue.agents['market_data'].tools
    with pytest.raises(PermissionError):
        registry.execute('propose_gap_fill', ToolContext(AppConfig(),None,'r','market_data','',{}),
                         allowed=catalogue.agents['market_data'].tools)
    bad=tmp_path/'bad.yaml'
    bad.write_text('''version: 1\nagents:\n  evil:\n    name: Evil\n    goal: Bad\n    description: Bad\n    profile: Bad\n    tools: [shell_exec]\n''')
    with pytest.raises(ValueError,match='unknown tools'):
        AgentCatalogue(bad,known_tools=registry.names)


def test_parameter_validation():
    assert _validated_params({'series_id':'ABC','tickers':['AAPL','MSFT']})['series_id']=='ABC'
    for params in ({'api_token':'secret'}, {'raw_series':[1,2,3]},
                   {'large':'x'*5000}, {'arr':list(range(1000))}):
        with pytest.raises((TypeError,ValueError)):
            _validated_params(params)
    assert _parse_action('```json\n{"action":"get_market_history"}\n```',
                         {'get_market_history'}) == 'get_market_history'
    assert _parse_action('{"action":"exec_python"}',{'get_market_history'}) == 'final'
    with pytest.raises(ValueError):
        AgentRequest(prompt='bad',agent='gap_filling',workflow='quality_then_repair')


def test_store_agent_integrity(tmp_path):
    with SQLiteDBStore(tmp_path/'agents.db') as store:
        store.create_agent_run('abc','anomaly_detection',{'prompt_sha256':'hash'})
        store.add_agent_event('abc','anomaly_detection','completed','Analyzed series')
        store.add_agent_artifact('file123','abc','anomaly_detection','chart',
                                 str(tmp_path/'a.png'),{'kind':'chart'})
        assert store.get_agent_run('abc')['status']=='running'
        store.update_agent_run('abc','completed','Done')
        assert len(store.list_agent_events('abc'))==1
        assert len(store.list_agent_artifacts('abc'))==1
        store.connection.execute('DELETE FROM agent_runs WHERE run_id=?',('abc',))
        store.connection.commit()
        assert store.list_agent_events('abc')==[]
        assert store.list_agent_artifacts('abc')==[]
        with pytest.raises(ValueError,match='credentials'):
            store.create_agent_run('bad','test',{'api_token':'x'})


def _stub_graph_runtime(monkeypatch):
    """Run the real Python agent nodes with a tiny graph stand-in offline."""
    graph=types.ModuleType('langgraph.graph')
    graph.START='start'; graph.END='end'
    class StateGraph:
        def __init__(self,*args):self.nodes={};self.routes={}
        def add_node(self,n,callback):self.nodes[n]=callback
        def add_edge(self,*args):pass
        def add_conditional_edges(self,node,route,choices):self.routes[node]=(route,choices)
        def compile(self,checkpointer=None):return self
        def invoke(self,state,config=None):
            current='agent'
            for _ in range(30):
                state.update(self.nodes[current](state))
                if current in self.routes:
                    router,choices=self.routes[current]
                    current=choices[router(state)]
                    if current=='end':return state
                elif current=='verification':return state
                else:raise RuntimeError('Unknown test graph route')
            raise RuntimeError('Graph did not terminate')
    graph.StateGraph=StateGraph
    graph_types=types.ModuleType('langgraph.types')
    graph_types.Command=lambda resume:resume
    checkpoint=types.ModuleType('langgraph.checkpoint.sqlite')
    class SqliteSaver:
        @staticmethod
        def from_conn_string(path):return contextlib.nullcontext(object())
    checkpoint.SqliteSaver=SqliteSaver
    for name,module in [('langgraph',types.ModuleType('langgraph')),
                        ('langgraph.graph',graph),
                        ('langgraph.types',graph_types),
                        ('langgraph.checkpoint',types.ModuleType('langgraph.checkpoint')),
                        ('langgraph.checkpoint.sqlite',checkpoint)]:
        monkeypatch.setitem(sys.modules,name,module)


def test_chained_workflow_db_artifacts(monkeypatch,tmp_path):
    _stub_graph_runtime(monkeypatch)
    # The full anomaly service imports optional Qdrant/LangGraph dependencies.
    # Mock its contract for a pure offline agent-orchestration test.
    import types
    anomaly_service=types.ModuleType('stratflow.services.anomaly')
    anomaly_service.create_anomaly_service=lambda method, config: types.SimpleNamespace(
        analyze=lambda series:types.SimpleNamespace(
            threshold=3.0, summary={'n_anomalies':1,'method':method}))
    monkeypatch.setitem(sys.modules,'stratflow.services.anomaly',anomaly_service)
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    settings=AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'series.db')))
    original=pd.Series(np.linspace(90,102,220), index=pd.date_range(
                       '2026-01-01',periods=220,freq='B',tz='UTC'))
    original.iloc[20:23]=np.nan
    with SQLiteDBStore(tmp_path/'series.db') as store:
        store.insert_series('EQ',original)
        service=AgentWorkflowService(settings,store=store,checkpoint_path=tmp_path/'checkpoint.db')
        response=service.run(AgentRequest(
            workflow='quality_then_repair',prompt='Screen and prepare an unapproved gap proposal',
            parameters={'series_id':'EQ','anomaly_method':'statistical',
                        'gap_method':'forward_fill'},llm_enabled=False,output_format='pdf'))
        assert response.status=='completed'
        trace=service.get_run(response.run_id)
        events=trace['events']
        assert any(x['event']=='tool_observation' for x in events)
        assert {x['agent_id'] for x in events} >= {'anomaly_detection','gap_filling'}
        assert any(x['kind']=='pdf' for x in trace['artifacts'])
        assert all(Path(x['file_path']).is_file() for x in trace['artifacts'])
        assert store.select_series('EQ').equals(original)
        assert any(x['series_id'].startswith('agent_proposal_') for x in store.list_series())
        assert store.get_agent_run(response.run_id)['status']=='completed'


def test_real_langgraph_checkpoint_integration(tmp_path,monkeypatch):
    """Actual graph/checkpoint integration runs in a fully installed Python 3.11 env."""
    pytest.importorskip('langgraph')
    pytest.importorskip('langgraph.checkpoint.sqlite')
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    config=AppConfig(database=DatabaseSettings(sqlite_path=str(tmp_path/'data.db')))
    index=pd.date_range('2026-01-01',periods=180,freq='B',tz='UTC')
    series=pd.Series(np.linspace(80,100,180),index=index)
    with SQLiteDBStore(tmp_path/'data.db') as store:
        store.insert_series('EQUITY',series)
        workflow=AgentWorkflowService(config,store=store,checkpoint_path=tmp_path/'checkpoints.db')
        result=workflow.run(AgentRequest(agent='gap_filling',prompt='Propose repair',
            parameters={'series_id':'EQUITY','gap_method':'forward_fill'},llm_enabled=False))
        assert result.status=='completed'
        assert (tmp_path/'checkpoints.db').exists()


def test_chart_and_publisher_embed_real_image(monkeypatch,tmp_path):
    monkeypatch.setenv('STRATFLOW_HOME',str(tmp_path/'home'))
    from stratflow.llm_agents.publishing import publish_agent_answer
    from stratflow.llm_agents.tools import ToolContext
    import zipfile
    store=SQLiteDBStore(tmp_path/'series.db')
    try:
        run_id='chart_test'
        store.create_agent_run(run_id,'market_data',{'prompt_sha256':'example'})
        dates=pd.date_range('2026-01-01',periods=10,freq='D',tz='UTC')
        store.insert_series('EQ',pd.Series(np.linspace(10,20,10),index=dates))
        tool=default_tool_registry()
        # Pass the real DBStore; do not write or read chart data through the LLM.
        result=tool.execute('plot_time_series',ToolContext(
            AppConfig(),store,run_id,'anomaly_detection','Show price',{'series_id':'EQ'}),
            allowed=('plot_time_series',))
        assert len(result.artifact_ids)==1
        assert Path(store.list_agent_artifacts(run_id)[0]['file_path']).is_file()
        for fmt in ('docx','pdf','markdown','html','email_draft'):
            artifact=publish_agent_answer(store,run_id=run_id,agent_id='anomaly_detection',
                title='Equity quality',answer='Evidence shows a price increase.',kind=fmt)
            record=[item for item in store.list_agent_artifacts(run_id)
                    if item['artifact_id']==artifact][0]
            assert Path(record['file_path']).stat().st_size>50
            if fmt=='docx':
                with zipfile.ZipFile(record['file_path']) as z:
                    assert any(name.startswith('word/media/') for name in z.namelist())
            if fmt=='email_draft':
                assert 'Subject: Equity quality' in Path(record['file_path']).read_text()
    finally:
        store.close()
