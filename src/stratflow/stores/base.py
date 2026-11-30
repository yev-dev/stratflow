"""Backend-independent contract for a nearest-neighbour vector store."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Neighbor:
    id: int
    distance: float  # Always smaller = closer across backends
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, vectors: np.ndarray, metadata: Sequence[dict[str, Any]]) -> None:
        """Replace or insert vectors with sequential IDs."""

    @abstractmethod
    def query(
        self, vector: np.ndarray, k: int, filters: Mapping[str, Any] | None = None
    ) -> list[Neighbor]:
        """Return nearest neighbours in ascending Euclidean distance."""

