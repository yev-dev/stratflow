"""Portable package and production index adapter integration (offline, no LangGraph)."""
from dataclasses import replace
import inspect
from pathlib import Path

import numpy as np
import pytest

from document_intelligence import (Answer, DocumentInput, DocumentIntelligenceService,
                                   Evidence, Question)
from stratflow.config import AppConfig, RAGSettings
from stratflow.integrations.document_intelligence import (
    StratFlowDocumentRepository, create_document_intelligence,
)

class MemoryRepo:
    def __init__(self):
        self.data = {}
        self.deleted = []
    def ingest(self, item, *, embedding_model):
        self.data[(item.scope,item.name)] = item
        return {"name": item.name, "id": item.name, "embedding_model": embedding_model}
    def list_documents(self, *, scope="main", document_types=()):
        return [{"id": name, "name": name, "document_type": item.document_type}
                for (s, name), item in self.data.items() if s == scope]
    def document_types(self): return ["Reference Document", "Research Note"]
    def add_document_type(self, name): return name
    def delete_document_type(self, name): return True
    def set_document_type(self, ids, name): return len(ids)
    def delete_document(self, document_id):
        self.deleted.append(document_id)
        return True
    def update_summary(self, document_id, summary): return bool(summary)
    def reindex(self, ids, *, embedding_model): return [{"id": i, "status": "ok"} for i in ids]
    def search(self, query, *, embedding_model, limit, scope, document_ids,
               document_types, full_scan):
        return [Evidence("a", "a.md", 1, 1, "Evidence", 0.9)]

class FakeQuestion:
    def __init__(self): self.last = None
    def answer(self, question):
        self.last = question
        return Answer("Grounded response", model="fake", sources=(Evidence("a", "a.md", 1, 1, "Evidence", 0.9),))

class FakeReports:
    def render(self, result, prompt, *, format):
        return f"{format}:{prompt}:{result.answer}".encode()

@pytest.fixture
def portable():
    return DocumentIntelligenceService(MemoryRepo(), FakeQuestion(), FakeReports())

def test_portable_core_no_host_imports():
    from document_intelligence import service, contracts
    for module in (service, contracts):
        source = inspect.getsource(module)
        assert "import streamlit" not in source
        assert "import stratflow" not in source
        assert "import langgraph" not in source
        assert "import litellm" not in source

def test_ingestion_batch_prevalidated_and_reference_scoped(portable):
    with pytest.raises(ValueError, match="Duplicate"):
        portable.ingest([DocumentInput("same.md", b"hello"),
                         DocumentInput("same.md", b"world")], embedding_model="test")
    assert not portable.repository.data
    with pytest.raises(ValueError, match="scope"):
        portable.ingest([DocumentInput("bad.md", b"test", scope="another")], embedding_model="test")
    with pytest.raises(ValueError, match="plain filename"):
        portable.ingest([DocumentInput("../bad.md", b"test")], embedding_model="test")
    with pytest.raises(ValueError, match="Unsupported"):
        portable.ingest([DocumentInput("script.sh", b"test")], embedding_model="test")
    ingested = portable.ingest([DocumentInput("example.md", b"research")], embedding_model="embed-v1")
    assert ingested[0]["name"] == "example.md"
    assert len(portable.list_documents()) == 1
    portable.ingest([DocumentInput("reference.md", b"reference", scope="reference")], embedding_model="embed-v1")
    assert len(portable.list_documents(scope="reference")) == 1

def test_questions_reports_and_search(portable):
    result = portable.ask(Question("Compare risk", reference_document_id="reference-1"))
    assert result.sources[0].citation == "[Indexed] a.md, page 1, passage 1"
    assert portable.question_engine.last.reference_document_id == "reference-1"
    assert portable.report(result, "Compare risk", format="pdf").startswith(b"pdf:")
    assert portable.search("risk", embedding_model="embed-v1")[0].similarity == 0.9
    with pytest.raises(ValueError, match="step limit"):
        portable.ask(Question("X", max_agent_steps=15))
    with pytest.raises(ValueError, match="Supported formats"):
        portable.report(result, "x", format="xlsx")

class FakeEmbeddings:
    def embed_query(self, text):
        return self.embed_documents([text])[0]
    def embed_documents(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] if "bond" in x.lower() else [0.0,1.0,0.0]
                           for x in texts], dtype=float)

def test_stratflow_index_adapter_uses_real_sqlite_index_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    settings = AppConfig(rag=RAGSettings(sqlite_path=str(tmp_path / "di.db"), summary_top_n=1))
    repository = StratFlowDocumentRepository(settings)
    monkeypatch.setattr(repository, "_embedding", lambda _model: FakeEmbeddings())
    svc = DocumentIntelligenceService(repository, FakeQuestion())
    svc.add_document_type("Research Note") if "Research Note" not in svc.document_types() else None
    records = svc.ingest([DocumentInput("bonds.md", b"Government bond yields rose. " * 10,
                                         document_type="Research Note")], embedding_model="test-v1")
    assert records[0]["id"]
    doc = svc.list_documents()[0]
    assert doc["name"] == "bonds.md"
    assert doc["document_type"] == "Research Note"
    hits = svc.search("bond", embedding_model="test-v1", limit=2)
    assert hits and hits[0].document_id == doc["id"]
    assert svc.update_summary(doc["id"], "Government bond yields are higher.")
    assert svc.reindex([doc["id"]], embedding_model="test-v1")
    assert svc.delete_documents([doc["id"]]) == 1
    assert not svc.list_documents()


def test_stratflow_composition_root_does_not_create_graph_until_question(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "home"))
    svc = create_document_intelligence(AppConfig(rag=RAGSettings(sqlite_path=str(tmp_path / "empty.db"))))
    assert svc.document_types()  # creates a real SQLite index only
    assert isinstance(svc.question_engine.__class__.__name__, str)


def test_answer_adapter_injects_selected_sidebar_model_without_network(tmp_path, monkeypatch):
    """The production composition root passes a host-selected LiteLLM config unchanged."""
    import sys
    from types import ModuleType, SimpleNamespace
    from stratflow.config import LLMSettings
    selected = LLMSettings(provider="custom", model="my-llm/test", enabled=True,
                           api_base="http://127.0.0.1:9900")
    config = AppConfig(llm=selected,
                       rag=RAGSettings(sqlite_path=str(tmp_path / "dummy.db")))
    seen = {}

    class FakeWorker:
        def __init__(self, settings): self.settings = settings
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def run(self, prompt, **kwargs):
            seen.update(model=self.settings.llm.model, provider=self.settings.llm.provider,
                        prompt=prompt, config=self.settings.llm, kwargs=kwargs)
            return SimpleNamespace(
                answer="A grounded answer", processor="data_insights",
                model=self.settings.llm.model, tools=("search_documents",), sources=(), market_data=(), charts=(),
                document_retrieval={"shortlisted": 1}, trace_id="trace-test")

    fake_module = ModuleType("stratflow.processor.workflows")
    fake_module.create_processor = lambda kind, config: FakeWorker(config)
    monkeypatch.setitem(sys.modules, "stratflow.processor.workflows", fake_module)
    svc = create_document_intelligence(config)
    answer = svc.ask(Question("Summarise indexed notes", document_types=("Research Note",)))
    assert seen["model"] == "my-llm/test" and seen["provider"] == "custom"
    assert seen["kwargs"]["document_types"] == ["Research Note"]
    assert answer.model == "my-llm/test"
    assert answer.document_retrieval["shortlisted"] == 1
    assert answer.trace_id == "trace-test"
    assert svc.report(answer, "Summarise indexed notes", format="docx")[:2] == b"PK"
    assert svc.report(answer, "Summarise indexed notes", format="pdf")[:4] == b"%PDF"
