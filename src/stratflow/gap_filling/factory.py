"""Factory with explicit lookahead controls."""

from stratflow.config import GapFillingSettings

from .base import GapFiller
from .proxies import ProxyBase, ProxyDirectFill, ProxyScaledFill

_PROXY_STRATEGIES: dict[str, type[ProxyBase]] = {
    "proxy_direct": ProxyDirectFill,
    "proxy_scaled": ProxyScaledFill,
}

def register_proxy_filler(name: str, strategy: type[ProxyBase]) -> None:
    """Register trusted, in-house proxy algorithms without editing UI code."""
    if not name.startswith("proxy_") or not issubclass(strategy, ProxyBase):
        raise ValueError("Proxy method must start proxy_ and derive from ProxyBase")
    if name in _PROXY_STRATEGIES:
        raise ValueError(f"Duplicate proxy method: {name}")
    _PROXY_STRATEGIES[name] = strategy

from .methods import (
    ForwardFill,
    KalmanFilter,
    LinearInterpolation,
    RandomForestFill,
    RollingMedian,
    TimeInterpolation,
)


def create_gap_filler(settings: GapFillingSettings, *, proxy=None) -> GapFiller:
    if settings.method in _PROXY_STRATEGIES:
        if proxy is None:
            raise ValueError("Proxy gap filling requires an explicitly supplied proxy series")
        return _PROXY_STRATEGIES[settings.method](proxy)
    constructors = {
        "forward_fill": lambda: ForwardFill(),
        "linear": lambda: LinearInterpolation(),
        "time": lambda: TimeInterpolation(),
        "rolling_median": lambda: RollingMedian(window=settings.window),
        "kalman": lambda: KalmanFilter(
            process_var=settings.kalman_process_var,
            measurement_var=settings.kalman_measurement_var,
        ),
        "random_forest": lambda: RandomForestFill(
            min_training_rows=settings.min_training_rows,
        ),
    }
    if settings.method not in constructors:
        raise ValueError(f"Unknown gap filling method: {settings.method}")
    filler = constructors[settings.method]()
    if not filler.causal and not settings.allow_lookahead:
        raise ValueError(
            f"{settings.method} uses future observations; set allow_lookahead=true "
            "only for retrospective repair, never live anomaly detection"
        )
    return filler
