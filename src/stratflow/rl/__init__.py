"""Optional reinforcement-learning-based time-series construction.

Statistical and ML detector features need no LLM, Qdrant or network connection.
RAG is available explicitly through FeatureBuilder(anomaly_method='rag').
"""
from .environment import CAUSAL_ACTIONS, RETROSPECTIVE_ACTIONS, GapSelectionEnvironment
from .features import ANOMALY_OPTIONS, FEATURE_NAMES, FeatureBuilder
from .inference import RLConstructionOutput, construct_with_policy
from .policy import LinUCBPolicy
from .simulation import GapEpisode, make_episodes, synthetic_equity
from .training import TrainingOutput, evaluate_policy, train_bandit

__all__ = ["CAUSAL_ACTIONS", "RETROSPECTIVE_ACTIONS", "ANOMALY_OPTIONS", "FEATURE_NAMES",
           "GapSelectionEnvironment", "FeatureBuilder", "RLConstructionOutput",
           "construct_with_policy", "LinUCBPolicy", "GapEpisode", "make_episodes",
           "synthetic_equity", "TrainingOutput", "evaluate_policy", "train_bandit"]
