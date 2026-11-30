"""Leakage-aware artificial gap experiments for financial market series."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GapEpisode:
    """One decision point; hidden truth is available to the reward, NOT the policy."""
    observed: pd.Series  # Ends at the end of the gap: no future observations
    truth: pd.Series     # Held out from all state and policy calculations
    start: int
    end: int
    split: str

    @property
    def gap_length(self) -> int:
        return self.end - self.start


def synthetic_equity(n: int = 900, *, seed: int = 42) -> pd.Series:
    """Synthetic positive equity price levels with different volatility regimes."""
    if n < 260:
        raise ValueError("n must be >=260 for a chronological training example")
    rng = np.random.default_rng(seed)
    volatility = np.where(np.arange(n) < n * .60, .009, .018)
    returns = .0002 + volatility * rng.standard_normal(n)
    for i in (int(n * .34), int(n * .72)):
        returns[i] -= .055  # Market shock is genuine and must not be erased
    values = 100. * np.exp(np.cumsum(returns))
    return pd.Series(values, index=pd.bdate_range("2022-01-03", periods=n),
                     name="SYNTH_EQUITY")


def make_episodes(series: pd.Series, *, per_split: int = 60, seed: int = 42,
                  min_history: int = 130, lengths: tuple[int, ...] = (1, 2, 3, 5, 8),
                  train_fraction: float = .60, validation_fraction: float = .20
                  ) -> dict[str, list[GapEpisode]]:
    """Sample gap positions in CHRONOLOGICAL train/validation/test bands.

    Feature builders only see ``observed`` which ends at ``end``; the agent is
    never passed the clean future nor the hidden ``truth`` used for reward.
    Overlapping episodes within a band are not independent. For conservative
    validation, split by complete asset/date blocks and purge neighbouring gaps.
    """
    if not isinstance(series.index, pd.DatetimeIndex) or series.isna().any():
        raise ValueError("Training source must be a complete timestamp-indexed series")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and
            train_fraction + validation_fraction < 1):
        raise ValueError("Invalid chronological split fractions")
    if per_split < 1 or min(lengths) < 1:
        raise ValueError("per_split and gap lengths must be positive")
    n = len(series)
    cuts = [min_history, int(n * train_fraction),
            int(n * (train_fraction + validation_fraction)), n]
    if any(b-a < max(lengths) + 3 for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Not enough observations for chronological splits")
    rng = np.random.default_rng(seed)
    outputs: dict[str, list[GapEpisode]] = {}
    for name, low, high in zip(("train", "validation", "test"), cuts, cuts[1:]):
        episodes = []
        for _ in range(per_split):
            length = int(rng.choice(lengths))
            start = int(rng.integers(low, high - length + 1))
            end = start + length
            # No current or later prices are made visible to the policy.
            observed = series.iloc[:end].copy()
            truth = series.iloc[start:end].copy()
            observed.iloc[start:end] = np.nan
            episodes.append(GapEpisode(observed, truth, start, end, name))
        outputs[name] = sorted(episodes, key=lambda e: e.start)
    return outputs
