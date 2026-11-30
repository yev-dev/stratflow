"""LangGraph tool routing and processor behavior with offline model doubles."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from stratflow.agents import select_tools
from stratflow.clients.embedding import EmbeddingClient
from stratflow.clients.llm import LLMClient
from stratflow.config import load_app_config
from stratflow.db.factory import create_db_store
from stratflow.processor.index import SQLiteDocumentIndex
from stratflow.processor.workflows import create_processor


class FakeEmbeddings(EmbeddingClient):
    def embed_documents(self, texts):
        return np.asarray([[1.0, 2.0, 3.0] for _ in texts])


def fake_completion(**kwargs):
    user = kwargs["messages"][-1]["content"]
    if 'Return only JSON' in user:
        if "describe_series" in user:
            content = '{"tools":["describe_series", "__dangerous__"]}'
        else:
            content = '{"tools":["search_documents", "__dangerous__"]}'
    else:
        content = "Grounded answer based on: " + user[-110:]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                           usage={})


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.setenv("STRATFLOW_HOME", str(tmp_path / "stratflow"))
    monkeypatch.delenv("STRATFLOW_PROFILE", raising=False)
    config = load_app_config(profile="dev")
    llm = LLMClient(config.llm, completion_fn=fake_completion)
    embedding = FakeEmbeddings()
    return config, llm, embedding


def test_data_insight_processor_retrieves_grounded_sources(setup):
    config, llm, embeddings = setup
    with SQLiteDocumentIndex(config.rag) as index:
        info = index.ingest("quarter.md", b"Risk losses rose in the quarter.",
                            embeddings, embedding_model=config.embedding.model)
        with create_processor("data_insights", config, llm=llm,
                              embeddings=embeddings, index=index) as processor:
            result = processor.run("How did risk change?", document_ids=[info["id"]])
        assert result.processor == "data_insights"
        assert "search_documents" in result.tools
        assert "__dangerous__" not in result.tools
        assert len(result.sources) == 1
        assert "Grounded answer" in result.answer


def test_time_series_processor_describes_stored_series(setup):
    config, llm, embeddings = setup
    with create_db_store(config.database) as store:
        values = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2026-01-01", periods=3))
        store.upsert_series("eurusd", values)
    with create_processor("time_series", config, llm=llm, embeddings=embeddings) as processor:
        result = processor.run("How volatile was EUR/USD?", series_id="eurusd")
    assert "describe_series" in result.tools
    assert "Grounded answer" in result.answer
    assert not result.sources


def test_reject_unregistered_processor_and_tool(setup):
    config, llm, embeddings = setup
    with pytest.raises(ValueError, match="Unknown workflow processor"):
        create_processor("remote_shell", config, llm=llm, embeddings=embeddings)
    assert "__dangerous__" not in select_tools(llm, "risk", processor="data_insights")


def test_reference_comparison_uses_separate_index_and_type_filter(setup):
    config, llm, embeddings = setup
    with SQLiteDocumentIndex(config.rag) as index:
        risk = index.ingest("risk_view.md", b"Market risk is elevated because of rates.",
                            embeddings, embedding_model=config.embedding.model,
                            document_type="Market Risk View")
        index.ingest("research.md", b"Researchers expect earnings growth.",
                     embeddings, embedding_model=config.embedding.model,
                     document_type="Research Note")
        ref = index.ingest("comparison.md", b"The desk sees falling risk appetite.",
                           embeddings, embedding_model=config.embedding.model,
                           scope="reference")
        with create_processor("data_insights", config, llm=llm,
                              embeddings=embeddings, index=index) as worker:
            result = worker.run(
                "Compare the desk perspective with the risk view",
                document_types=["Market Risk View"], reference_document_id=ref["id"],
            )
        assert result.tools == ("compare_documents",)
        assert any(source.scope == "reference" for source in result.sources)
        assert any(source.scope == "main" and source.document_id == risk["id"]
                   for source in result.sources)
        assert all(source.document != "research.md" for source in result.sources)
        assert "Grounded answer" in result.answer


def test_comparison_without_main_docs_returns_explicit_gap(setup):
    config, llm, embeddings = setup
    with SQLiteDocumentIndex(config.rag) as index:
        ref = index.ingest("comparison.md", b"The desk expects higher risk.",
                           embeddings, embedding_model=config.embedding.model,
                           scope="reference")
        with create_processor("data_insights", config, llm=llm,
                              embeddings=embeddings, index=index) as worker:
            result = worker.run("Compare it", reference_document_id=ref["id"])
        assert "No matching main-corpus passages" in result.answer
        assert all(source.scope == "reference" for source in result.sources)


def test_reference_mode_is_rejected_for_timeseries_workflow(setup):
    config, llm, embeddings = setup
    with create_processor("time_series", config, llm=llm,
                          embeddings=embeddings) as worker:
        with pytest.raises(ValueError, match="only for Data Insights"):
            worker.run("Compare", reference_document_id="anything")



def test_instructions_reach_their_document_stage(setup, monkeypatch):
    config, _, embeddings = setup
    calls = []
    queries = []
    def completion(**kwargs):
        calls.append(kwargs["messages"][-1]["content"])
        return fake_completion(**kwargs)
    llm = LLMClient(config.llm, completion_fn=completion)
    with SQLiteDocumentIndex(config.rag) as index:
        info = index.ingest("risk.md", b"Margins increased.", embeddings,
                            embedding_model=config.embedding.model)
        search = index.search
        def record(query, *args, **kwargs):
            queries.append(query)
            return search(query, *args, **kwargs)
        monkeypatch.setattr(index, "search", record)
        with create_processor("data_insights", config, llm=llm, embeddings=embeddings, index=index) as worker:
            worker.run("Assess the change", document_ids=[info["id"]], stage_instructions={
                "planning": "Choose document search", "retrieval": "Look for margins",
                "synthesis": "Present two bullets"})
    assert any("Choose document search" in msg for msg in calls)
    assert any("Look for margins" in q for q in queries)
    assert "Present two bullets" in calls[-1] and "Choose document search" not in calls[-1]


def test_document_template_library_excludes_workflow_settings():
    from stratflow.processor.prompts import load_prompt_library
    assert set(load_prompt_library()) == {
        "summarise", "risks", "compare", "financial_trends", "validate",
    }


def test_react_followup_keeps_selection_and_deduplicates_evidence():
    from stratflow.agents.contracts import ToolExecution
    from stratflow.clients.llm import LLMResponse
    from stratflow.processor.index import SourceHit
    from stratflow.processor.workflows import DataInsightProcessor

    hit = SourceHit("doc1", "report.md", 1, 1, "Annual volatility is 12%.", 1.0)
    definition = SourceHit("doc1", "report.md", 2, 3, "Daily closes were used.", 0.8)
    queries = []
    requests = []

    def execute(name, **kwargs):
        assert name == "search_documents"
        assert kwargs["document_ids"] == ["doc1"]
        queries.append(kwargs["prompt"])
        sources = (hit,) if len(queries) == 1 else (hit, definition)
        return ToolExecution(name, hit.text, sources)

    def request(req):
        requests.append(req)
        if len(requests) == 1:
            return LLMResponse('{"action":"search_documents","query":"Which sampling frequency?"}', "test")
        return LLMResponse("Grounded synthesis", "test")

    processor = DataInsightProcessor.__new__(DataInsightProcessor)
    processor.config = load_app_config()
    processor.registry = SimpleNamespace(execute=execute)
    processor.llm = SimpleNamespace(request=request)
    result = processor._react_graph(2).invoke({
        "prompt": "Explain volatility", "document_ids": ["doc1"],
        "stage_instructions": {"retrieval": "Use the reporting period"},
        "allowed_tools": ("search_documents",),
    })
    assert result["answer"] == "Grounded synthesis"
    assert queries == [
        "Explain volatility\nRetrieval instructions: Use the reporting period",
        "Which sampling frequency?\nRetrieval instructions: Use the reporting period",
    ]
    assert requests[-1].context.count(hit.text) == 1
    assert definition.citation in requests[-1].context


def test_comparison_includes_selected_document_missed_by_global_ranking():
    from stratflow.agents.tools import ResearchTools
    from stratflow.processor.index import SourceHit

    reference = SourceHit("ref", "reference.md", 1, 0, "Uses daily returns.", 0.99, "reference")
    primary = SourceHit("a", "first.md", 1, 0, "Uses weekly returns.", 0.95)
    secondary = SourceHit("b", "second.md", 3, 0, "Uses daily returns.", 0.70)

    def search(query, embeddings, *, document_ids, scope, **kwargs):
        if scope == "reference":
            return [reference]
        assert kwargs["document_types"] == ["Research Note"]
        if document_ids == ["missing"]:
            return []
        return [secondary] if document_ids == ["b"] else [primary]

    tools = ResearchTools.__new__(ResearchTools)
    tools.config = load_app_config()
    tools.index = SimpleNamespace(search=search)
    tools.embeddings = None
    result = tools._compare("Compare methods", ["a", "b", "missing"], ["Research Note"], "ref")
    assert result.sources == (reference, primary, secondary)
    assert "without supplied excerpts: missing" in result.text
