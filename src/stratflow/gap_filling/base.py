"""Gap filling result and guarantees shared by all methods."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GapFillResult:
    original: pd.Series
    filled: pd.Series
    missing_mask: pd.Series
    method: str
    causal: bool

    @property
    def n_filled(self) -> int:
        return int((self.missing_mask & self.filled.notna()).sum())

    @property
    def n_unresolved(self) -> int:
        return int((self.missing_mask & self.filled.isna()).sum())


class GapFiller(ABC):
    name: str
    causal: bool = True

    def fill(self, series: pd.Series) -> GapFillResult:
        if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
            raise TypeError("Gap filling expects a Series with DatetimeIndex")
        if not series.index.is_unique:
            raise ValueError("Gap filling does not allow duplicate timestamps")
        original = pd.to_numeric(series.sort_index(), errors="raise").astype(float)
        if np.isinf(original.to_numpy()).any():
            raise ValueError("Infinite values are not valid gaps")
        if original.notna().sum() == 0:
            raise ValueError("Cannot fill a completely empty time series")
        mask = original.isna()
        output = self._fill(original.copy()).rename(series.name)
        if not output.index.equals(original.index):
            raise ValueError("Gap filling changed the time index")
        if not np.array_equal(output[~mask].to_numpy(), original[~mask].to_numpy()):
            raise ValueError("Gap filling modified observed values")
        return GapFillResult(original=original, filled=output, missing_mask=mask,
                             method=self.name, causal=self.causal)

    @abstractmethod
    def _fill(self, series: pd.Series) -> pd.Series:
        """Fill missing values, leaving observed values untouched."""
