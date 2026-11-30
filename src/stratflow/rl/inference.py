"""Apply a frozen policy to real gaps. No ground-truth access during inference."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .environment import GapSelectionEnvironment
from .features import FeatureBuilder
from .policy import LinUCBPolicy
from .simulation import GapEpisode


@dataclass(frozen=True)
class RLConstructionOutput:
    series: pd.Series
    decisions: pd.DataFrame


def construct_with_policy(series: pd.Series, policy: LinUCBPolicy,
                          features: FeatureBuilder,
                          environment: GapSelectionEnvironment) -> RLConstructionOutput:
    """Repair contiguous gaps from left to right; retain original observations.

    A gap at the beginning is left unresolved and flagged rather than filled
    using future observations. ``truth`` is an empty placeholder in inference.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("Series requires a DatetimeIndex")
    out = series.sort_index().astype(float).copy()
    missing = out.isna().to_numpy()
    starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    decisions = []
    for start in starts:
        end = int(start)
        while end < len(out) and missing[end]:
            end += 1
        if start < 30:
            decisions.append({"start": out.index[start], "length": end-start,
                              "action": "unresolved_insufficient_history"})
            continue
        # Observe ONLY up to gap end, never after it (even if the caller has it).
        prefix = out.iloc[:end].copy()
        case = GapEpisode(prefix, prefix.iloc[start:end].copy(), int(start), end, "inference")
        state = features.from_episode(case)
        action = policy.choose(state)
        values = environment.construct(case, action)
        out.iloc[start:end] = values.to_numpy()
        decisions.append({"start": out.index[start], "length": end-start,
                          "action": action})
    return RLConstructionOutput(out, pd.DataFrame(decisions))
