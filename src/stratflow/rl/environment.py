"""Candidate evaluation and leak-free action constraints."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from stratflow.gap_filling import create_gap_filler
from .simulation import GapEpisode

CAUSAL_ACTIONS = ("forward_fill", "rolling_median", "kalman")
RETROSPECTIVE_ACTIONS = ("linear", "time", "random_forest")


@dataclass(frozen=True)
class ActionOutcome:
    action: str
    reward: float
    mae: float
    return_distortion: float
    imputed: pd.Series


class GapSelectionEnvironment:
    """Bandit reward oracle, used ONLY to evaluate or train on synthetic gaps.

    Do not supply an agent with hidden truth in production. Reject any future
    looking filler unless a retrospective backfill experiment explicitly opts in.
    """

    def __init__(self, config: AppConfig, *, retrospective: bool = False,
                 mae_weight: float = 1.0, return_weight: float = 0.15):
        self.config = config
        self.retrospective = retrospective
        self.mae_weight = mae_weight
        self.return_weight = return_weight
        self.actions = CAUSAL_ACTIONS + (RETROSPECTIVE_ACTIONS if retrospective else ())

    def construct(self, episode: GapEpisode, action: str) -> pd.Series:
        if action not in self.actions:
            raise ValueError(f"Action {action!r} not allowed in this environment")
        cfg = replace(self.config.gap_filling, method=action,
                      allow_lookahead=self.retrospective, enabled=True)
        result = create_gap_filler(cfg).fill(episode.observed)
        imputed = result.filled.iloc[episode.start:episode.end]
        if imputed.isna().any():
            raise ValueError("Candidate filler cannot resolve this gap")
        return imputed

    def evaluate(self, episode: GapEpisode, action: str) -> ActionOutcome:
        imputed = self.construct(episode, action)
        true = episode.truth.to_numpy(dtype=float)
        predicted = imputed.to_numpy(dtype=float)
        scale = max(abs(float(episode.observed.iloc[episode.start - 1])), 1e-8)
        mae = float(np.mean(np.abs(predicted - true)) / scale)
        previous = float(episode.observed.iloc[episode.start - 1])
        true_returns = np.diff(np.r_[previous, true]) / scale
        pred_returns = np.diff(np.r_[previous, predicted]) / scale
        risk_error = float(np.mean(np.abs(true_returns - pred_returns)))
        reward = -(self.mae_weight * mae + self.return_weight * risk_error)
        return ActionOutcome(action, reward, mae, risk_error, imputed)
