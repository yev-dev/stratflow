"""Deterministically generate five editable Jupyter notebooks.

This is a bulk artifact-generation command. The notebooks are checked in to
the source archive, so end users need not run this script unless regenerating.
"""

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

SCENARIOS = {
    "fx_spot": {
        "filename": "01_fx_spot_prices.ipynb",
        "title": "FX spot prices — EUR/USD",
        "motivation": (
            "Detect a bad or stale FX spot quote without mistaking a genuine market move "
            "for a data-quality error. The generator creates spot levels with diffusion "
            "and three isolated artificial misquotes near the end of the sample."
        ),
        "transform": (
            "**Transform:** log returns, `log(P[t]/P[t−1])`, rather than raw spot "
            "levels. Differences in level across exchange-rate regimes should not "
            "automatically be anomalies. The detector still needs market-session "
            "and cross-rate validation in production."
        ),
        "discussion": (
            "In production compare against multiple liquidity venues, bid/ask "
            "spreads, triangulation, market holidays and session-specific volatility. "
            "A large valid central-bank event is not necessarily a bad FX tick."
        ),
    },
    "fx_vol": {
        "filename": "02_fx_implied_volatility.ipynb",
        "title": "FX implied volatility — EUR/USD ATM",
        "motivation": (
            "Detect suspicious implied-volatility quotes in a synthetic EUR/USD "
            "ATM-vol series with mean reversion and three artificial price errors."
        ),
        "transform": (
            "**Transform:** first differences in **volatility percentage points**, "
            "`100 * (IV[t]−IV[t−1])`. For example, 9.5% to 10.5% is +1.0 "
            "volatility point, not a 1% return."
        ),
        "discussion": (
            "For production FX vol checks, compare tenor buckets, ATM/RR/BF quotes, "
            "surface no-arbitrage constraints and scheduled data releases. This is a "
            "single-tenor, single-quote demonstration, not a smile model."
        ),
    },
    "equity": {
        "filename": "03_equity_prices.ipynb",
        "title": "Equity prices — hypothetical stock",
        "motivation": (
            "Simulate an equity with positive drift, changing prices and deliberate "
            "large quotation errors. Test anomaly detectors without training on the "
            "intentionally corrupted end-of-sample observations."
        ),
        "transform": (
            "**Transform:** daily log returns. Raw equity price levels trend and "
            "are typically non-stationary. Actual historical data must be adjusted "
            "for corporate actions such as splits and dividends."
        ),
        "discussion": (
            "Real market surveillance should consider trading halts, splits, ex-dividend "
            "dates, venue differences and intraday liquidity. A valid earnings gap is "
            "not automatically a price error."
        ),
    },
    "equity_vol": {
        "filename": "04_equity_implied_volatility.ipynb",
        "title": "Equity implied volatility — ATM",
        "motivation": (
            "Simulate an ATM equity-option implied-volatility time series with "
            "persistent volatility and anomalous volatility quote spikes."
        ),
        "transform": (
            "**Transform:** volatility-point changes, not log-price returns. "
            "The baseline is a positive mean-reverting IV level quoted in decimals "
            "(for example, 0.24 means 24% annualised volatility)."
        ),
        "discussion": (
            "Production checks should consider the volatility surface, moneyness, "
            "tenor, vega, earnings events, skew and bid/ask quality. This example "
            "does not fit an arbitrage-free option volatility surface."
        ),
    },
    "bond": {
        "filename": "05_bond_prices.ipynb",
        "title": "Bond prices — synthetic 5-year fixed-coupon bond",
        "motivation": (
            "Generate a mean-reverting yield path, translate it to fixed-coupon bond "
            "prices, and inject three isolated pricing errors. Distinguish a price "
            "dislocation from the normal relationship between yield and bond value."
        ),
        "transform": (
            "**Transform:** daily **price-point differences** (per 100 face). "
            "For a production bond portfolio, duration/DV01-adjusted price residuals "
            "against a yield curve or evaluated price would be preferable."
        ),
        "discussion": (
            "This simplified constant-maturity bond reprices a fixed five-year "
            "cash-flow schedule on each date. It does not simulate accrued interest, "
            "day-count, roll-down, credit spread, liquidity or coupon settlement."
        ),
    },
}


def md(source: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {},
            "source": dedent(source).strip() + "\n"}


def code(source: str, cell_id: str) -> dict:
    return {"cell_type": "code", "id": cell_id, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": dedent(source).strip() + "\n"}


def build_case(kind: str, info: dict[str, str]) -> dict:
    cells = [
        md(f"""
        # {info['title']}: anomaly detection

        {info['motivation']}

        **Learning objectives:**

        1. Simulate a market level series with labelled anomalous quotes.
        2. Select an instrument-appropriate stationary transformation.
        3. Compare statistical, vector-based and ML anomaly detectors.
        4. Retrieve similar historical patterns from Qdrant.
        5. Inspect episode-level alerts and discuss financial-data limitations.

        All prices and anomalies are **simulated**, not investment signals.
        """, f"{kind}-intro"),
        code("""
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import display
        from stratflow import AnomalyPipeline, Settings, generate_market_case
        from stratflow.plots import plot_series, plot_detector_comparison

        pd.set_option("display.precision", 5)
        """, f"{kind}-imports"),
        md("## 1. Generate data and known data-quality anomalies", f"{kind}-data-title"),
        code(f"""
        scenario = generate_market_case("{kind}", n=700, seed=101)
        levels = scenario.level
        changes = scenario.observations
        injections = list(scenario.injected_timestamps)

        print(scenario.title)
        print("Level units:", scenario.units)
        print("Model input:", scenario.transform)
        print("Known injected anomaly dates:", [str(ts.date()) for ts in injections])
        display(pd.DataFrame({{"level": levels, "model_change": changes}}).tail(10))
        """, f"{kind}-data"),
        code("""
        figure = plot_series(levels, title=scenario.title, ylabel=scenario.units,
                             anomalies=injections)
        display(figure)
        plt.close(figure)
        """, f"{kind}-level-chart"),
        md(f"""
        ## 2. Why the transformation matters

        {info['transform']}

        The library receives `scenario.observations`, not raw levels.
        Transformations and cleaning must be learned from historical data only.
        """, f"{kind}-transform-title"),
        code("""
        print("Number of model observations:", len(changes))
        display(changes.describe().to_frame("transformed_change"))
        print("Lag-one autocorrelation:", round(changes.autocorr(lag=1), 4))
        chart = plot_series(changes, title="Model input: transformed changes",
                            ylabel=scenario.transform)
        display(chart)
        plt.close(chart)
        """, f"{kind}-changes"),
        md("""
        ## 3. Run three detectors through the same LangGraph pipeline

        Each run uses a **chronological** split: 60% historical reference, 20%
        threshold calibration and 20% monitoring. The selected detector is created
        by its factory; Qdrant is accessed through a separate vector-store adapter.

        The LLM is intentionally disabled here so the comparison is deterministic.
        """, f"{kind}-model-title"),
        code("""
        reports = {}
        for method in ("statistical", "vector", "ml"):
            settings = Settings(
                detector=method,
                vector_backend="qdrant",  # Qdrant runs locally in memory
                window_size=30,
                neighbors=5,
                contamination=0.02,
                llm_enabled=False,
            )
            reports[method] = AnomalyPipeline(settings).analyze(changes)

        comparison = pd.DataFrame([
            {"detector": name, "monitored_windows": len(report.data),
             "flagged_windows": report.summary["n_anomalies"],
             "anomaly_episodes": report.summary["n_events"],
             "threshold": report.threshold}
            for name, report in reports.items()
        ]).set_index("detector")
        display(comparison)
        """, f"{kind}-compare"),
        md("""
        ## 4. Compare anomaly scores and alerts

        The three scores live on different scales. Dividing each by its own
        calibrated threshold puts the threshold at 1 for this visual comparison;
        it does **not** make the scores statistically equivalent.
        """, f"{kind}-score-title"),
        code("""
        score_plot = plot_detector_comparison(reports)
        display(score_plot)
        plt.close(score_plot)
        """, f"{kind}-score-chart"),
        code("""
        # Evaluate synthetic injection dates with a one-business-day tolerance.
        # This is a targeted smoke check, not a full classifier evaluation.
        def recovered_injections(report, dates):
            flags = report.data.is_anomaly
            return sum(bool(flags.reindex(
                [date, date + pd.offsets.BDay(1)], fill_value=False
            ).any()) for date in dates)

        display(pd.DataFrame({
            "detector": list(reports),
            "recovered_of_3": [recovered_injections(r, injections)
                               for r in reports.values()],
        }).set_index("detector"))
        """, f"{kind}-recovery"),
        md("""
        ## 5. Historical context with vector retrieval

        The vector detector retrieves similar historical windows. High nearest-
        neighbour distance implies the current pattern is unfamiliar relative to
        the reference set; it does **not** prove an erroneous price.
        """, f"{kind}-retrieval-title"),
        code("""
        vector_report = reports["vector"]
        display(pd.DataFrame(vector_report.nearest_patterns))
        display(pd.DataFrame(vector_report.summary["events"]).head(10))
        print(vector_report.explanation)
        """, f"{kind}-retrieval"),
        md("""
        ## 6. Swap the ML implementation or enable an optional local LLM

        `MLWindowDetector` can swap between Isolation Forest and novelty-mode
        Local Outlier Factor using configuration only. The optional LiteLLM
        investigation layer can call a locally running Ollama model. It does not
        influence anomaly thresholds or detected flags.
        """, f"{kind}-extensions-title"),
        code("""
        lof_report = AnomalyPipeline(Settings(
            detector="ml", ml_algorithm="lof", window_size=30,
            contamination=0.02,
        )).analyze(changes)
        print("LOF episodes:", lof_report.summary["n_events"])

        RUN_LOCAL_LLM = False  # Change to True only after starting Ollama
        if RUN_LOCAL_LLM:
            llm_report = AnomalyPipeline(Settings(
                detector="vector", vector_backend="qdrant",
                window_size=30, llm_enabled=True,
                llm_model="ollama/llama3.2",
                llm_api_base="http://localhost:11434",
            )).analyze(changes)
            print(llm_report.explanation)
        else:
            print("Local LLM disabled; deterministic explanation used above.")
        """, f"{kind}-extensions"),
        md(f"""
        ## 7. Financial interpretation and next steps

        {info['discussion']}

        **Useful extensions:** benchmark against rolling MAD and EWMA, monitor
        false positives per instrument/regime, evaluate with walk-forward splits,
        and incorporate bid/ask, reference sources and labelled data-quality events.
        The optional LiteLLM/Ollama stage can explain scores, but must not decide
        whether observations are erroneous.
        """, f"{kind}-discussion"),
    ]
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                     "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for kind, info in SCENARIOS.items():
        target = NOTEBOOKS / info["filename"]
        target.write_text(json.dumps(build_case(kind, info), indent=2) + "\n",
                          encoding="utf-8")
        print(f"Generated {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

