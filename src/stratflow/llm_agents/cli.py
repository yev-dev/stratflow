"""Standalone stratflow_agents CLI; shares profiles, SQLite and LiteLLM configuration."""
import argparse
import json
from pathlib import Path
from stratflow.config import load_app_config
from . import AgentWorkflowService, AgentCatalogue, AgentRequest


def main(argv=None):
    parser=argparse.ArgumentParser(description='stratflow specialist-agent workflows')
    parser.add_argument('--profile',choices=['dev','data','uat','prod'],default='dev')
    parser.add_argument('--list-agents',action='store_true')
    parser.add_argument('--list-workflows',action='store_true')
    parser.add_argument('--list-tools',action='store_true',help='List approved Python tool adapters')
    parser.add_argument('--validate-config',action='store_true',help='Check agent/prompt/tool YAML without a model call')
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--agent')
    choice.add_argument('--workflow')
    parser.add_argument('--prompt',default='')
    parser.add_argument('--resume',metavar='RUN_ID',help='Resume a paused human-approval gate')
    parser.add_argument('--actor',help='Named human reviewer for approval/feedback')
    parser.add_argument('--decision',choices=['approved','rejected'],help='Approval decision for --resume')
    parser.add_argument('--reason',default='',help='Human rationale for approval or feedback')
    parser.add_argument('--show-run',metavar='RUN_ID',help='Inspect persisted run, gates and verification')
    parser.add_argument('--feedback-run',metavar='RUN_ID',help='Submit feedback on completed run')
    parser.add_argument('--feedback',choices=['accepted','needs_revision','rejected'])

    parser.add_argument('--params',help='JSON file containing safe tool parameters')
    parser.add_argument('--llm',action='store_true',help='Enable LiteLLM ReAct decisions')
    parser.add_argument('--format',choices=['markdown','html','docx','pdf','email_draft'],default='markdown')
    args=parser.parse_args(argv)
    from .tools import default_tool_registry
    registry = default_tool_registry()
    catalogue=AgentCatalogue(known_tools=registry.names)
    if args.list_tools:
        for name in sorted(registry.names):
            print(f"{name}: {registry.description(name)}")
        return 0
    if args.validate_config:
        from stratflow.services.construction_prompts import load_construction_prompts
        from stratflow.agents.templates import load_agent_templates
        from stratflow.config import DEFAULT_LLM_CONFIG_DIR
        import yaml
        playbooks = load_construction_prompts()
        templates = load_agent_templates()
        anomaly = yaml.safe_load((DEFAULT_LLM_CONFIG_DIR / "anomaly_instructions.yaml").read_text())
        missing = {x.agent_id for x in playbooks.values()} - set(catalogue.agents)
        if missing: raise ValueError(f"Prompts reference missing agents: {sorted(missing)}")
        print(json.dumps({"valid": True, "agents": len(catalogue.agents),
                          "workflows": len(catalogue.workflows), "tools":len(registry.names),
                          "construction_prompts":len(playbooks),
                          "general_agent_templates":len(templates),
                          "anomaly_instructions":len(anomaly)}, indent=2))
        return 0
    if args.list_agents:
        for item in catalogue.agents.values():print(f'{item.id}: {item.goal}')
        return 0
    if args.list_workflows:
        for item in catalogue.workflows.values():print(f'{item.id} [{item.mode}]: {" -> ".join(item.steps or item.candidates)}')
        return 0
    params=json.loads(Path(args.params).read_text()) if args.params else {}
    if not isinstance(params,dict):parser.error('--params must be a JSON object')
    config=load_app_config(profile=args.profile)
    with AgentWorkflowService(config) as workflow:
        if args.show_run:
            snapshot=workflow.get_run(args.show_run)
            print(json.dumps(snapshot,indent=2,default=str))
            return 0
        if args.feedback_run:
            if not args.actor or not args.feedback:
                parser.error('--feedback-run requires --actor and --feedback')
            print(workflow.submit_feedback(args.feedback_run,actor=args.actor,
                     decision=args.feedback,comment=args.reason))
            return 0
        if args.resume:
            if not args.actor or not args.decision:
                parser.error('--resume requires --actor and --decision')
            answer=workflow.resume(args.resume,actor=args.actor,
                    decision=args.decision,reason=args.reason)
        else:
            answer=workflow.run(AgentRequest(prompt=args.prompt,agent=args.agent,
                      workflow=args.workflow,parameters=params,llm_enabled=args.llm,
                      output_format=args.format))
        print(answer.answer)
        print(f'Run ID: {answer.run_id} · {answer.status}')
        snapshot=workflow.get_run(answer.run_id)
        if snapshot['pending_approval']:
            print('HUMAN APPROVAL REQUIRED:')
            print(json.dumps(snapshot['pending_approval'],indent=2,default=str))
            print('Resume using --resume RUN_ID --decision approved --actor YOUR_NAME')
        for item in snapshot['artifacts']:
            print(f'Artifact: {item["file_path"]}')
        if snapshot['verifications']:
            print(f"Verification: {snapshot['verifications'][-1]['status']}")
    return 0

if __name__=='__main__':raise SystemExit(main())
