"""Factory/service facades, lazily loaded to keep optional ML/RAG backends isolated."""

__all__ = ["create_anomaly_service", "TimeSeriesConstructionService", "ConstructionWorkflowService", "ResearchService", "ModelEvaluationService"]


def __getattr__(name):
    if name == "create_anomaly_service":
        from .anomaly import create_anomaly_service
        return create_anomaly_service
    if name == "TimeSeriesConstructionService":
        from .construction import TimeSeriesConstructionService
        return TimeSeriesConstructionService
    if name == "ConstructionWorkflowService":
        from .construction_workflow import ConstructionWorkflowService
        return ConstructionWorkflowService
    if name == "ResearchService":
        from .research import ResearchService
        return ResearchService
    if name == "ModelEvaluationService":
        from .research import ModelEvaluationService
        return ModelEvaluationService
    raise AttributeError(name)
