"""Document Intelligence remains a first-class StratFlow feature on all surfaces."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import inspect
import pandas as pd
import pytest
from document_intelligence import Answer, Evidence, Question
from stratflow.config import AppConfig
from stratflow.excel.facade import StratFlowExcelService, CAPABILITIES
from stratflow.excel.cli import export_template

class StubDocService:
    def __init__(self):
        self.seen = []
        self.last_answer = Answer(answer="Grounded answer", model="fake-llm",
            sources=(Evidence("1", "research.md", 1, 1, "Market risk", 0.9),))
    def list_documents(self, **kw): self.seen.append(('list',kw)); return [{'id':'1','name':'research.md'}]
    def document_types(self): return ['Research Note']
    def ingest(self, documents, **kw):
        self.seen.append(('ingest',kw,documents));return [{'id':'2','name':documents[0].name}]
    def search(self, query, **kw):
        self.seen.append(('search',query,kw)); return list(self.last_answer.sources)
    def ask(self, question): self.seen.append(('ask',question));return self.last_answer
    def report(self, result, prompt, **kw): self.seen.append(('report',kw));return b'PDF' if kw['format']=='pdf' else b'PK'
    def reindex(self, ids, **kw): self.seen.append(('reindex',ids));return [{'id':x,'status':'ok'} for x in ids]
    def update_summary(self, document_id, summary): self.seen.append(('summary',document_id));return True
    def delete_documents(self, ids): self.seen.append(('delete',ids));return len(ids)

@pytest.fixture
def service(monkeypatch):
    excel = StratFlowExcelService(AppConfig())
    stub = StubDocService()
    monkeypatch.setattr(excel,'document_service',lambda:stub)
    return excel,stub

def test_document_library_search_reference_and_report(service):
    excel,stub=service
    assert 'document_intelligence' in CAPABILITIES
    assert excel.documents().iloc[0]['name']=='research.md'
    assert excel.document_types().iloc[0,0]=='Research Note'
    hits=excel.search_documents('credit risk',document_ids=('1',),scope='reference',limit=3)
    assert hits.iloc[0]['citation'].startswith('[Indexed]')
    assert stub.seen[-1][2]['scope']=='reference'
    assert stub.seen[-1][2]['document_ids']==('1',)
    with pytest.raises(ValueError,match='Enable'):
        excel.ask_documents('Summarise')
    excel.config=replace(excel.config,llm=replace(excel.config.llm,enabled=True))
    answer=excel.ask_documents('Summarise',reference_document_id='policy-1')
    assert answer.model=='fake-llm'
    assert stub.seen[-1][1].reference_document_id=='policy-1'
    assert excel.export_document_answer(answer,'Summarise',format='pdf')==b'PDF'

def test_document_import_safety_and_maintenance(service,tmp_path):
    excel,stub=service
    p=tmp_path/'research.md';p.write_bytes(b'research example')
    assert excel.ingest_document(p,document_type='Research Note')['id']=='2'
    assert stub.seen[-1][2][0].document_type=='Research Note'
    with pytest.raises(ValueError,match='real local'):
        excel.ingest_document(tmp_path)
    with pytest.raises(ValueError,match='real local'):
        excel.ingest_document(tmp_path/'missing.md')
    assert excel.update_document_summary('1','summary')
    assert len(excel.reindex_documents(('1',)))==1
    assert excel.delete_documents(('1',))==1

def test_ui_config_notebook_and_macro_surfaces(tmp_path):
    root=Path(__file__).resolve().parents[1]
    from stratflow.config import load_app_config
    settings=load_app_config()
    assert 'Document Intelligence' in settings.dashboard.enabled_tabs
    page=(root/'dashboard/tabs/document_intelligence.py').read_text()
    assert 'create_document_intelligence' in page
    macro=(root/'excel/vba/StratFlowMacros.bas').read_text()
    from stratflow.excel import addin
    for action in ['document_list','document_types','document_ingest','document_search',
                   'document_ask','document_reindex','document_update_summary','document_delete']:
        assert callable(getattr(addin,action))
        assert f'sf.{action}()' in macro
    outputs=export_template(tmp_path)
    assert len(outputs)==3
    assert 'SF_Documents_Ask' in (tmp_path/'StratFlowMacros.bas').read_text()
    import nbformat
    notebook=nbformat.read(root/'notebooks/27_document_intelligence_jupyter_excel.ipynb',as_version=4)
    nbformat.validate(notebook)
    assert any('StratFlowExcelService' in cell.source for cell in notebook.cells)
    assert any('DocumentIntelligenceService' in cell.source for cell in notebook.cells)
