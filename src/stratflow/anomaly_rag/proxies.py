"""Proxy-adjusted, causal numeric RAG for target-vs-benchmark anomaly detection."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from stratflow.config import AppConfig
from stratflow.data import validate_series

from .instructions import AnomalyInstruction, parse_proxy_weights
from .workflow import AnomalyRAGProcessor, AnomalyRAGReport


@dataclass(frozen=True)
class EquityProxyScenario:
    """Illustrative stock and three indexes, with known idiosyncratic bad ticks."""

    target: pd.Series
    proxies: pd.DataFrame
    injected_timestamps: tuple[pd.Timestamp, ...]
    market_shock_timestamps: tuple[pd.Timestamp, ...]


def generate_equity_proxy_case(n: int = 800, seed: int = 2026) -> EquityProxyScenario:
    """Correlated market/sector moves plus equity-only spikes and reversals.

    The shared market shocks are NOT labelled anomalies; only deviations from
    the proxy relationship are. This simulates expected vs erroneous quotes.
    """
    if not 250 <= n <= 10000:
        raise ValueError("Equity proxy demo requires 250-10000 business days")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n, tz="UTC")
    market = rng.normal(0.00025, 0.010, n)
    sector = rng.normal(0, 0.0035, n)
    common_shocks = [int(n * 0.87), int(n * 0.94)]
    market[common_shocks[0]] += 0.075
    market[common_shocks[1]] -= 0.080
    proxy_returns = pd.DataFrame({
        "SP500": market + rng.normal(0, 0.001, n),
        "TECH": 1.30 * market + sector + rng.normal(0, 0.0012, n),
        "SECTOR": 0.85 * market + 1.7 * sector + rng.normal(0, 0.001, n),
    }, index=dates)
    benchmark = proxy_returns @ np.array([0.50, 0.35, 0.15])
    target_returns = 0.00015 + 1.15 * benchmark + rng.normal(0, 0.0017, n)
    errors = [int(n * f) for f in (0.84, 0.91, 0.97)]
    labels: list[pd.Timestamp] = []
    for position, shock in zip(errors, (0.090, -0.085, 0.110)):
        target_returns.iloc[position] += shock
        target_returns.iloc[position + 1] -= shock
        labels.extend((dates[position], dates[position + 1]))
    targets = pd.Series(125 * np.exp(np.cumsum(target_returns)), index=dates,
                        name="Simulated stock price")
    indexes = 100 * np.exp(proxy_returns.cumsum())
    indexes.index.name = "date"
    return EquityProxyScenario(targets, indexes, tuple(labels),
                               tuple(dates[i] for i in common_shocks))


def _validate_prices(target: pd.Series, proxies: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    target = validate_series(target)
    if not isinstance(proxies, pd.DataFrame) or proxies.empty:
        raise ValueError("Provide at least one proxy price series as a DataFrame")
    if len(proxies.columns) != len(set(proxies.columns)):
        raise ValueError("Proxy names must be unique")
    if len(proxies.columns) > 12:
        raise ValueError("At most 12 proxy series are supported")
    columns = [validate_series(proxies[column].rename(str(column)))
               for column in proxies.columns]
    validated = pd.concat(columns, axis=1)
    # No implicit alignment, backfilling or interpolation: an index mismatch
    # could silently introduce lookahead or change the underlying basket.
    if not target.index.equals(validated.index):
        raise ValueError("Target and proxies must have identical timestamp indexes; "
                         "align or fill gaps explicitly before detection")
    if (target <= 0).any() or (validated <= 0).any().any():
        raise ValueError("Proxy RAG expects positive price levels for log returns")
    return target, validated


def _weights(names: list[str], parameters: AnomalyInstruction,
             supplied: Mapping[str, float] | None) -> pd.Series:
    weights = dict(supplied) if supplied is not None else parse_proxy_weights(
        parameters.proxy_weights)
    if parameters.proxy_mode == "none":
        raise ValueError("Set proxy_mode: single or basket in your instruction")
    if parameters.proxy_mode == "single" and len(names) != 1:
        raise ValueError("Single proxy mode requires exactly one proxy")
    if parameters.proxy_mode == "basket" and len(names) < 2:
        raise ValueError("Basket mode requires two or more proxies")
    if not weights:
        weights = dict.fromkeys(names, 1.0)
    if set(weights) != set(names):
        raise ValueError("proxy_weights names must match the supplied proxy columns")
    vector = pd.Series(weights, index=names, dtype=float)
    if not np.isfinite(vector.to_numpy()).all() or (vector <= 0).any():
        raise ValueError("All proxy weights must be finite and positive")
    return vector / vector.sum()


class ProxyAnomalyRAGProcessor:
    """RAG retrieval on target returns unexplained by an in-sample proxy basket.

    Fit the target/basket regression on training observations only; freeze the
    alpha/beta for calibration and monitoring. RAG indexes solely historical
    unexplained residuals, making market-wide moves less likely to be flagged.
    """

    def __init__(self, config: AppConfig, *, llm_enabled: bool = False):
        self.config = config
        self.inner = AnomalyRAGProcessor(config, llm_enabled=llm_enabled)

    def run(self, target: pd.Series, proxies: pd.DataFrame,
            parameters: AnomalyInstruction, *, template: str = "equity_proxy",
            weights: Mapping[str, float] | None = None,
            known_labels: list[pd.Timestamp] | None = None) -> AnomalyRAGReport:
        target, proxies = _validate_prices(target, proxies)
        normalised = _weights(list(proxies.columns), parameters, weights)
        log_target = np.log(target).diff().iloc[1:]
        log_proxies = np.log(proxies).diff().iloc[1:]
        basket = log_proxies @ normalised
        n_train = int(len(basket) * self.config.anomaly.train_fraction)
        if n_train < parameters.window_size + parameters.top_k_similar_windows + 2:
            raise ValueError("Not enough historical data to estimate proxy relationship")
        historical = basket.iloc[:n_train].to_numpy()
        if float(historical.std()) < 1e-8:
            raise ValueError("Historical benchmark has insufficient variation")
        design = np.column_stack([np.ones(n_train), historical])
        alpha, beta = np.linalg.lstsq(design, log_target.iloc[:n_train].to_numpy(),
                                      rcond=None)[0]
        expected = pd.Series(alpha + beta * basket.to_numpy(), index=basket.index)
        residual = (log_target - expected).rename("proxy_adjusted_log_return")
        result = self.inner.run(residual, parameters, template=template,
                                known_labels=known_labels)
        extended = result.scores.assign(
            target_return=log_target.reindex(result.scores.index),
            basket_return=basket.reindex(result.scores.index),
            expected_return=expected.reindex(result.scores.index),
            target_price=target.reindex(result.scores.index),
        )
        summary = dict(result.summary)
        summary.update({
            "methodology": "training-only OLS target log-return on weighted proxy log-returns; "
                           "historical RAG retrieval on out-of-sample residual windows",
            "proxy_mode": parameters.proxy_mode,
            "proxy_weights": normalised.to_dict(),
            "proxy_beta": float(beta), "proxy_intercept": float(alpha),
            "proxy_fit_last_timestamp": basket.index[n_train - 1].isoformat(),
            "proxy_series": list(proxies.columns),
        })
        validation = dict(result.validation)
        monitored = basket.iloc[n_train + int(len(basket) * self.config.anomaly.calibration_fraction):]
        monitored_target = log_target.loc[monitored.index]
        diagnostic_design = np.column_stack([np.ones(len(monitored)), monitored.to_numpy()])
        _diagnostic_alpha, monitor_beta = np.linalg.lstsq(
            diagnostic_design, monitored_target.to_numpy(), rcond=None)[0]
        beta_shift = float(abs(monitor_beta - beta) / max(abs(beta), 0.1))
        tracking_ratio = float(residual.loc[monitored.index].std() /
                               max(residual.iloc[:n_train].std(), 1e-9))
        validation.update({
            "proxy_fit_training_only": True,
            "proxy_training_r_squared": float(1 - np.sum(
                (log_target.iloc[:n_train].to_numpy() - (design @ [alpha, beta])) ** 2
            ) / np.sum((log_target.iloc[:n_train].to_numpy()
                        - log_target.iloc[:n_train].mean()) ** 2)),
            "proxy_residual_std_reference": float(residual.iloc[:n_train].std()),
            "proxy_monitoring_beta_diagnostic_only": float(monitor_beta),
            "proxy_beta_relative_shift": beta_shift,
            "proxy_tracking_error_std_ratio": tracking_ratio,
            "proxy_correlation_reference": float(log_target.iloc[:n_train].corr(
                basket.iloc[:n_train])),
            "proxy_correlation_monitoring": float(monitored_target.corr(monitored)),
        })
        warnings = list(result.warnings)
        if beta_shift > 0.4:
            warnings.append("Proxy beta shift >40%: investigate factor/regime drift before refitting")
        if tracking_ratio > 2.5:
            warnings.append("Proxy tracking-error volatility >2.5x baseline: review "
                            "bad ticks, corporate actions and benchmark suitability")
        explanation = (
            f"**Proxy-adjusted benchmark comparison:** expected stock log returns "
            f"are alpha + beta × weighted index returns (alpha={alpha:.5g}, "
            f"beta={beta:.4g}). Weights: {normalised.to_dict()}. "
            "The regression was fitted using training data only. Historical "
            "RAG windows describe *unexplained returns*, not absolute price moves. "
            "A broad index sell-off explained by the basket may be normal; "
            "equity-only bad ticks can be flagged. Proxy mismatches, factor "
            "regime changes, dividends and stale index prices can create false alerts.\n\n"
            + result.explanation
        )
        return replace(result, scores=extended, summary=summary, warnings=tuple(warnings),
                       validation=validation, explanation=explanation)
