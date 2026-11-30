"""Train and evaluate the contextual bandit with no lookahead at inference."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .environment import GapSelectionEnvironment
from .features import FEATURE_NAMES, FeatureBuilder
from .policy import LinUCBPolicy
from .simulation import GapEpisode


@dataclass
class TrainingOutput:
    policy: LinUCBPolicy
    history: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def evaluate_policy(policy: LinUCBPolicy, episodes: list[GapEpisode],
                    features: FeatureBuilder, env: GapSelectionEnvironment,
                    *, baseline: str = "forward_fill") -> pd.DataFrame:
    """Holdout policy and baseline scores; no updates or exploration."""
    rows = []
    for case in episodes:
        x = features.from_episode(case)
        action = policy.choose(x)
        outcome = env.evaluate(case, action)
        base = env.evaluate(case, baseline)
        rows.append({"timestamp": case.observed.index[case.start],
                     "split": case.split, "gap_length": case.gap_length,
                     "action": action, "reward": outcome.reward,
                     "mae_pct": outcome.mae * 100,
                     "baseline_mae_pct": base.mae * 100,
                     "baseline_reward": base.reward,
                     "detector": features.anomaly_method})
    return pd.DataFrame(rows)


def train_bandit(train: list[GapEpisode], validation: list[GapEpisode],
                 test: list[GapEpisode], features: FeatureBuilder,
                 env: GapSelectionEnvironment, *, alpha: float = .25,
                 exploration: float = .30, seed: int = 42) -> TrainingOutput:
    """Bandit observes only chosen action's reward; truth never enters features."""
    policy = LinUCBPolicy(env.actions, len(FEATURE_NAMES), alpha=alpha, seed=seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train))
    logs = []
    for step, i in enumerate(order):
        case = train[int(i)]
        x = features.from_episode(case)
        action = policy.choose(x, explore=exploration)
        outcome = env.evaluate(case, action)
        policy.update(x, action, outcome.reward)
        logs.append({"step": step, "timestamp": case.observed.index[case.start],
                     "action": action, "gap_length": case.gap_length,
                     "reward": outcome.reward, "mae_pct": outcome.mae * 100})
    return TrainingOutput(policy, pd.DataFrame(logs),
                          evaluate_policy(policy, validation, features, env),
                          evaluate_policy(policy, test, features, env))
