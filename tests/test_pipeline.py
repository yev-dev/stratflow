import pytest

from stratflow.config import Settings
from stratflow.data import generate_demo
from stratflow.explainers import Explainer
from stratflow.pipeline import AnomalyPipeline


class StubLLM(Explainer):
    def explain(self, summary):
        return f"Mock explanation for {summary['n_anomalies']} anomalies"


@pytest.mark.parametrize("kind", ["statistical", "vector", "ml"])
def test_langgraph_end_to_end(kind):
    report = AnomalyPipeline(Settings(detector=kind, window_size=20)).analyze(
        generate_demo(n=400)
    )
    assert len(report.data) == 80
    assert report.data.is_anomaly.dtype == bool
    assert report.summary["n_reference"] == 240
    assert report.summary["n_anomalies"] >= 1
    assert 1 <= report.summary["n_events"] <= report.summary["n_anomalies"]
    assert "proof" in report.explanation


def test_optional_llm_graph_branch_uses_injected_explainer():
    report = AnomalyPipeline(
        Settings(detector="statistical", window_size=20, llm_enabled=True),
        explainer=StubLLM(),
    ).analyze(generate_demo(n=400))
    assert report.explanation.startswith("Mock explanation")


def test_rejects_non_finite_data():
    series = generate_demo(n=400)
    series.iloc[5] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        AnomalyPipeline().analyze(series)


def test_settings_reject_bad_threshold():
    with pytest.raises(ValueError, match="contamination"):
        Settings(contamination=0.9)

