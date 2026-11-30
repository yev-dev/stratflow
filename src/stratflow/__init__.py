"""Financial anomaly detection and time-series construction platform.

Large workflow dependencies are imported on demand, so lightweight research
components such as the contextual bandit can run independently.
"""
from stratflow.config import AppConfig, Settings, load_app_config
from stratflow.market_scenarios import MarketScenario, generate_market_case

__all__ = ["AnalysisReport", "AnomalyPipeline", "AppConfig", "MarketScenario", "Settings",
           "generate_market_case", "load_app_config"]
__version__ = "0.25.0"


def __getattr__(name):
    if name in {"AnalysisReport", "AnomalyPipeline"}:
        from stratflow.pipeline import AnalysisReport, AnomalyPipeline
        return {"AnalysisReport": AnalysisReport,
                "AnomalyPipeline": AnomalyPipeline}[name]
    raise AttributeError(name)
