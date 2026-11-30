"""Extensible, timestamp-safe proxy gap-filling strategies.

A proxy is an independently supplied, persisted, timestamp-indexed series.
NEVER align by row number or silently forward-fill a proxy. Direct level
substitution requires the reviewer to confirm compatible price units.
"""
from __future__ import annotations

from abc import ABC
import numpy as np
import pandas as pd

from .base import GapFiller


class ProxyBase(GapFiller, ABC):
    """Extension point for proprietary proxy estimators.

    Override ``_fill`` to implement a controlled estimator. The inherited
    ``fill`` method verifies time alignment and that original ticks do not move.
    """
    name = "proxy_base"
    causal = True

    def __init__(self, proxy: pd.Series):
        if not isinstance(proxy, pd.Series) or not isinstance(proxy.index, pd.DatetimeIndex):
            raise TypeError("Proxy must be a datetime-indexed pandas Series")
        if not proxy.index.is_unique:
            raise ValueError("Proxy timestamps must be unique")
        self.proxy = pd.to_numeric(proxy, errors="raise").astype(float).sort_index()
        if np.isinf(self.proxy.to_numpy()).any():
            raise ValueError("Proxy cannot contain infinity")
        if self.proxy.index.tz is None:
            self.proxy.index = self.proxy.index.tz_localize("UTC")
        else:
            self.proxy.index = self.proxy.index.tz_convert("UTC")

    def _aligned(self, original: pd.Series) -> pd.Series:
        idx = original.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")
        return self.proxy.reindex(idx).set_axis(original.index)


class ProxyDirectFill(ProxyBase):
    """Fill missing ticks with same-unit proxy levels at *exact* timestamps.

    Intended for replacement vendor observations of the SAME instrument and
    currency/units. Never apply direct index levels to an equity price.
    """
    name = "proxy_direct"

    def _fill(self, series: pd.Series) -> pd.Series:
        return series.combine_first(self._aligned(series))


class ProxyScaledFill(ProxyBase):
    """Causal rebased-return proxy: last observed target × proxy move.

    Rebase at the last observed target/proxy pair. For a gap t, estimate
    target[t] = target[anchor] * proxy[t]/proxy[anchor]. No future target
    observations are used, and missing proxy dates are never invented.
    Requires positive, comparable price-like levels.
    """
    name = "proxy_scaled"

    def _fill(self, series: pd.Series) -> pd.Series:
        proxy = self._aligned(series)
        out = series.copy()
        anchor_target = None
        anchor_proxy = None
        for i in range(len(out)):
            y, x = series.iloc[i], proxy.iloc[i]
            if pd.notna(y):
                if pd.notna(x) and x > 0 and y > 0:
                    anchor_target, anchor_proxy = float(y), float(x)
                else:
                    anchor_target = anchor_proxy = None
            elif anchor_target is not None and pd.notna(x) and x > 0:
                out.iloc[i] = anchor_target * float(x) / anchor_proxy
        return out
