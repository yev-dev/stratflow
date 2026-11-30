"""YAML-defined specialist agents, durable graphs and agent artifact downloads."""
from __future__ import annotations
import json
from pathlib import Path
import streamlit as st

from stratflow.llm_agents import AgentCatalogue, AgentRequest, AgentWorkflowService
from components.agent_definition import selected_agent_id


def render(context):
    from stratflow.clients.context import LLMContext
    config = LLMContext.config_from(context)

    st.subheader('Specialist agents & chained workflows')
    st.caption('YAML-defined agents use approved tools. SQLite stores compact run events, '
               'artifact references and LangGraph checkpoints—not entire time series.')
    try:
        catalogue=AgentCatalogue()
    except (OSError,ValueError) as exc:
        st.error(f'Invalid agent catalogue: {exc}')
        return
    selected=st.radio('Run', ['Single agent','Chained workflow'],horizontal=True,key='fai_agent_run_kind')
    if selected=='Single agent':
        selected_id=selected_agent_id('anomaly_detection', allowed_ids=tuple(catalogue.agents))
        spec=catalogue.agents[selected_id]
        st.markdown(f'**Goal:** {spec.goal}')
        st.caption(spec.description)
        st.write('Approved tools:', ', '.join(spec.tools))
        workflow=None
        agent=selected_id
    else:
        workflow=st.selectbox('Workflow',list(catalogue.workflows),key='fai_selected_workflow')
        st.caption(catalogue.workflows[workflow].description)
        with st.expander('Workflow goal and routing instructions',expanded=False):
            st.write(catalogue.workflows[workflow].goal)
            st.write(catalogue.workflows[workflow].instructions)
        definition=catalogue.workflows[workflow]
        st.write('Execution mode:',definition.mode)
        st.write('Agents:', ' → '.join(definition.steps or definition.candidates))
        if definition.approval_after:
            st.info('Human approval possible after: '+', '.join(definition.approval_after))
        agent=None
    with st.expander('LLM tool parameters — runnable examples', expanded=False):
        st.caption('The registered Python tools are described via stratflow_agents --list-tools. '
                   'Pass persisted IDs rather than price arrays; choose an agent whose allowlist '
                   'contains the requested tool.')
        examples = {
            'Series anomaly review': {'series_id': 'equity_prices', 'anomaly_method': 'statistical'},
            'Construction checkpoint': {'construction_run_id': 'REPLACE_WITH_RUN_ID'},
            'Stored market history': {'provider': 'local', 'tickers': ['SPY'],
                                      'start_date': '2025-01-01', 'end_date': '2025-03-31'},
            'RL policy inspection': {'series_id': 'equity_prices'},
        }
        for name, params in examples.items():
            st.markdown(f'**{name}**')
            st.code(json.dumps(params, indent=2), language='json')
    with st.expander('Task and tool arguments',expanded=True):
        prompt=st.text_area('Task / instruction',value='Review available evidence and explain data quality.',
                            key='fai_agent_prompt',height=100)
        st.caption('Use stored series IDs, document IDs or ticker symbols—not pasted price arrays. '
                   'Example: {"series_id":"equity_prices", "anomaly_method":"statistical"}')
        parameters=st.text_area('Tool parameters (JSON object)',value='{}',
                               key='fai_agent_parameters',height=125)
        llm_enabled=st.checkbox('Use LiteLLM ReAct reasoning',value=config.llm.enabled,
                               key='fai_agents_enable_llm',help='When off, agents run declared default tools without a model.')
        fmt=st.selectbox('Deliverable',('markdown','docx','pdf','html','email_draft'),
                         key='fai_agents_output_type')
    if st.button('Run agent workflow',type='primary',key='fai_execute_agent'):
        try:
            args=json.loads(parameters)
            if not isinstance(args,dict):
                raise ValueError('Tool arguments must be a JSON object')
            with AgentWorkflowService(config) as service:
                result=service.run(AgentRequest(prompt=prompt,agent=agent,workflow=workflow,
                     parameters=args,llm_enabled=llm_enabled,output_format=fmt))
                trace=service.get_run(result.run_id)
            st.session_state['fai_last_agent_run']=(result,trace)
        except (ValueError,TypeError,ImportError,RuntimeError,KeyError,OSError) as exc:
            st.error(f'Agent workflow failed: {type(exc).__name__}: {exc}')
    if 'fai_last_agent_run' in st.session_state:
        result,trace=st.session_state['fai_last_agent_run']
        (st.warning if result.status == 'awaiting_approval' else st.success)(
            f'Run {result.run_id} · {result.status}')
        st.markdown(result.answer)
        if trace['artifacts']:
            st.markdown('**Generated files**')
            for artifact in trace['artifacts']:
                path=Path(artifact['file_path'])
                if not path.is_file():
                    continue
                mime={'pdf':'application/pdf','docx':'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                      'markdown':'text/markdown','html':'text/html','email_draft':'message/rfc822',
                      'chart':'image/png', 'agent_narrative':'text/markdown'}.get(artifact['kind'],'application/octet-stream')
                st.download_button(f"Download {artifact['kind']} · {path.name}",
                    data=path.read_bytes(),file_name=path.name,mime=mime,
                    key='fai_agent_download_'+artifact['artifact_id'])
        with st.expander('Persisted agent events / ReAct trace',expanded=False):
            items=[{key:line.get(key) for key in ('created_at','agent_id','event','summary')}
                   for line in trace['events']]
            st.dataframe(items,use_container_width=True,hide_index=True)
            st.download_button('Download run events (.json)',
                data=json.dumps(trace['events'],indent=2,default=str),
                file_name=f"agent_run_{result.run_id}.json",mime='application/json',
                key='fai_agent_trace_download')
    st.divider()
    st.markdown('#### Resume / review a persisted workflow')
    st.caption('Approval checkpoints survive application restarts. Only a named human can '
               'approve or reject a pending step; an LLM cannot approve itself.')
    run_id=st.text_input('Existing run ID',key='fai_review_run_id')
    if run_id:
        try:
            with AgentWorkflowService(config) as service:
                snapshot=service.get_run(run_id.strip())
            run=snapshot['run']
            st.write('Status:',run['status'])
            gate=snapshot['pending_approval']
            if gate:
                st.warning(f"Approval requested by **{gate['agent_id']}**: {gate['reason']}")
                st.caption(str(gate['details'].get('summary',''))[:600])
                reviewer=st.text_input('Reviewer name or authenticated user ID',key='fai_approval_actor')
                rationale=st.text_area('Approval rationale',key='fai_approval_reason',height=75)
                left,right=st.columns(2)
                for col,decision,title in ((left,'approved','Approve and resume'),
                                           (right,'rejected','Reject proposal')):
                    with col:
                        if st.button(title,key='fai_approval_'+decision):
                            if not reviewer.strip():
                                st.error('Enter a named reviewer')
                            else:
                                try:
                                    with AgentWorkflowService(config) as service:
                                        result=service.resume(run_id.strip(),actor=reviewer,
                                               decision=decision,reason=rationale)
                                        latest=service.get_run(result.run_id)
                                    st.session_state['fai_last_agent_run']=(result,latest)
                                    st.success(f'Workflow result: {result.status}')
                                    st.rerun()
                                except (ValueError,RuntimeError,ImportError,KeyError) as exc:
                                    st.error(f'Could not resume: {type(exc).__name__}: {exc}')
            if snapshot['verifications']:
                with st.expander('Verification and feedback loop',expanded=True):
                    st.json(snapshot['verifications'][-1]['findings'])
                    st.dataframe(snapshot['feedback'],use_container_width=True,hide_index=True)
            if run['status'] in {'completed','needs_review','rejected'}:
                with st.expander('Submit human feedback',expanded=False):
                    actor=st.text_input('Feedback reviewer',key='fai_feedback_actor')
                    assessment=st.selectbox('Outcome',
                          ['accepted','needs_revision','rejected'],key='fai_feedback_value')
                    comment=st.text_area('Findings and recommended adjustments',key='fai_feedback_comment')
                    if st.button('Save feedback',key='fai_submit_feedback'):
                        try:
                            with AgentWorkflowService(config) as service:
                                service.submit_feedback(run_id.strip(),actor=actor,
                                    decision=assessment,comment=comment)
                            st.success('Human feedback recorded in SQLite')
                            st.rerun()
                        except (ValueError,KeyError) as exc:
                            st.error(str(exc))
        except (ValueError,KeyError) as exc:
            st.info(f'No matching workflow run: {exc}')
    st.caption('Email export creates a draft only. No email is sent automatically.')
