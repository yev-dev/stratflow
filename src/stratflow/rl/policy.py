"""Inspectable LinUCB contextual-bandit policy with portable JSON weights."""
import json
from pathlib import Path

import numpy as np


class LinUCBPolicy:
    def __init__(self, actions: tuple[str, ...], n_features: int,
                 *, alpha: float = .25, ridge: float = 1., seed: int = 42):
        if not actions or n_features < 1 or alpha < 0 or ridge <= 0:
            raise ValueError("Invalid LinUCB hyperparameters")
        self.actions = tuple(actions)
        self.n_features = n_features
        self.alpha = alpha
        self.ridge = ridge
        self.rng = np.random.default_rng(seed)
        self.A = {a: np.eye(n_features, dtype=float) * ridge for a in actions}
        self.b = {a: np.zeros(n_features, dtype=float) for a in actions}
        self.counts = {a: 0 for a in actions}

    def estimates(self, state: np.ndarray) -> dict[str, float]:
        state = np.asarray(state, dtype=float)
        if state.shape != (self.n_features,) or not np.isfinite(state).all():
            raise ValueError("State shape or values are invalid")
        scores = {}
        for action in self.actions:
            theta = np.linalg.solve(self.A[action], self.b[action])
            uncertainty = float(np.sqrt(max(state @ np.linalg.solve(
                self.A[action], state), 0)))
            scores[action] = float(theta @ state + self.alpha * uncertainty)
        return scores

    def choose(self, state: np.ndarray, *, explore: float = 0.) -> str:
        if not 0 <= explore <= 1:
            raise ValueError("explore must be in [0, 1]")
        if self.rng.random() < explore:
            return str(self.rng.choice(self.actions))
        scores = self.estimates(state)
        return max(self.actions, key=lambda action: scores[action])

    def update(self, state: np.ndarray, action: str, reward: float) -> None:
        if action not in self.A or not np.isfinite(reward):
            raise ValueError("Action/reward not valid")
        state = np.asarray(state, dtype=float)
        if state.shape != (self.n_features,) or not np.isfinite(state).all():
            raise ValueError("State shape or values are invalid")
        self.A[action] += np.outer(state, state)
        self.b[action] += state * reward
        self.counts[action] += 1

    def save(self, path: str | Path) -> None:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": "stratflow.linucb.v1", "actions": self.actions,
                   "n_features": self.n_features, "alpha": self.alpha,
                   "ridge": self.ridge, "counts": self.counts,
                   "A": {a: matrix.tolist() for a, matrix in self.A.items()},
                   "b": {a: vec.tolist() for a, vec in self.b.items()}}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LinUCBPolicy":
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if data.get("format") != "stratflow.linucb.v1":
            raise ValueError("Unknown policy format")
        obj = cls(tuple(data["actions"]), int(data["n_features"]),
                  alpha=float(data["alpha"]), ridge=float(data["ridge"]))
        obj.A = {a: np.asarray(data["A"][a], dtype=float) for a in obj.actions}
        obj.b = {a: np.asarray(data["b"][a], dtype=float) for a in obj.actions}
        obj.counts = {a: int(data["counts"][a]) for a in obj.actions}
        for a in obj.actions:
            if obj.A[a].shape != (obj.n_features, obj.n_features) or \
               obj.b[a].shape != (obj.n_features,) or not np.isfinite(obj.A[a]).all():
                raise ValueError("Corrupt policy weights")
        return obj
