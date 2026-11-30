"""Opt-in Gymnasium adapter for PPO research. Requires stratflow[rl].

Each step selects a filler for a *different synthetic gap episode*, so this
is a contextual bandit presented through Gymnasium. It is NOT yet a realistic
sequential market simulator whose actions change future observations.
"""

from .environment import GapSelectionEnvironment
from .features import FeatureBuilder
from .simulation import GapEpisode


def make_gym_env(episodes: list[GapEpisode], features: FeatureBuilder,
                 environment: GapSelectionEnvironment):
    try:
        import gymnasium as gym
        from gymnasium import spaces
    except ImportError as exc:
        raise ImportError("Install optional RL extras: pip install -e '.[rl]'") from exc
    import numpy as np

    if not episodes:
        raise ValueError("At least one training episode is required")

    class SelectionGym(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.action_space = spaces.Discrete(len(environment.actions))
            self.observation_space = spaces.Box(-1e6, 1e6,
                                                shape=(8,), dtype=np.float32)
            self.i = 0

        def _observation(self):
            return features.from_episode(episodes[self.i]).astype(np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.i = int(self.np_random.integers(len(episodes))) if options is None else int(
                options.get("start", 0))
            return self._observation(), {}

        def step(self, action):
            method = environment.actions[int(action)]
            case = episodes[self.i]
            outcome = environment.evaluate(case, method)
            self.i = (self.i + 1) % len(episodes)
            return (self._observation(), float(outcome.reward), False, False,
                    {"method": method, "mae_pct": outcome.mae * 100})

    return SelectionGym()
