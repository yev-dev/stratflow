"""Generate six self-contained, explanatory Seaborn gap-filling notebooks.

The notebook JSON is built with the standard library so regeneration works
before optional Jupyter/nbformat dependencies are installed.
"""

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

METHODS = [
    {
        "name": "forward_fill", "number": 6, "causal": True,
        "title": "Last observation carried forward (LOCF)",
        "intuition": (
            "Use the last known price or quote until the next genuine observation "
            "arrives. This is the simplest live-safe policy, but it creates artificial "
            "flat periods and understates short-term changes."
        ),
        "equation": "For missing x[t], set x_hat[t] = x_hat[t-1].",
        "parameters": "No learned parameters. Leading missing observations remain unresolved.",
        "use_case": "Short gaps in quotes that are expected to change infrequently.",
    },
    {
        "name": "linear", "number": 7, "causal": False,
        "title": "Linear interpolation",
        "intuition": (
            "Connect two observed points with a straight line. Every internal gap "
            "gets a fraction of the total move based on its position in the sequence. "
            "The right-hand endpoint comes from the future, so do not use this in live "
            "anomaly backtests."
        ),
        "equation": "x_hat[i] = x[a] + (i-a)/(b-a) * (x[b]-x[a]), for a < i < b.",
        "parameters": "Sequence positions are equally spaced; endpoint gaps are extrapolated flat.",
        "use_case": "Retrospective cleaning of uniformly sampled, smoothly varying observations.",
    },
    {
        "name": "time", "number": 8, "causal": False,
        "title": "Elapsed-time interpolation",
        "intuition": (
            "Similar to linear interpolation, but weights the movement by actual "
            "elapsed time. Friday-to-Monday and Monday-to-Tuesday gaps no longer "
            "receive equal weight. Future information is still required."
        ),
        "equation": "x_hat[t] = x[a] + (t-a)/(b-a) * (x[b]-x[a]) using timestamp durations.",
        "parameters": "Requires a valid DatetimeIndex; endpoint gaps are extrapolated flat.",
        "use_case": "Historical irregularly spaced market observations or business-day calendars.",
    },
    {
        "name": "rolling_median", "number": 9, "causal": True,
        "title": "Causal rolling median",
        "intuition": (
            "Replace a missing point with the median of the previous N available "
            "values, including earlier imputed values. The median is resistant to "
            "isolated spikes compared with a rolling mean."
        ),
        "equation": "x_hat[t] = median(x_hat[t-window], ..., x_hat[t-1]).",
        "parameters": "window=10 by default; a leading gap without history remains NaN.",
        "use_case": "Relatively stable implied-volatility quotes or noisy mid-price data.",
    },
    {
        "name": "kalman", "number": 10, "causal": True,
        "title": "Scalar Kalman filter (random-walk state model)",
        "intuition": (
            "Maintain a latent estimate and its uncertainty. Predict it one step "
            "forward, update it when a market observation is present, and use the "
            "prediction when a value is missing. A higher process variance permits "
            "faster changes; a higher measurement variance trusts observations less."
        ),
        "equation": (
            "Predict: P_prior=P_prev+Q. If observed: K=P_prior/(P_prior+R); "
            "m=m_prior+K*(x-m_prior), P=(1-K)*P_prior. If missing: x_hat=m_prior."
        ),
        "parameters": "process_var=0.0001 and measurement_var=0.01 in absolute squared value units; calibrate separately by instrument.",
        "use_case": "Causal smoothing and prediction with sporadic missing quotes.",
    },
    {
        "name": "random_forest", "number": 11, "causal": False,
        "title": "Random forest regression (experimental ML)",
        "intuition": (
            "Fit an ensemble of decision trees on observed rows using elapsed time, "
            "weekday seasonality and prior-value proxy features. Predict missing "
            "observations with the learned nonlinear relationships. Training uses "
            "observations from the entire sample, including future dates, so this "
            "is a retrospective research imputer, not a live-safe procedure."
        ),
        "equation": "x_hat[t] = mean(tree_j(features[t])) over 80 bootstrapped trees.",
        "parameters": "At least 20 observed rows; 80 trees, maximum depth 7, seed 42.",
        "use_case": "Historical repair where repeated calendar-dependent patterns exist.",
    },
]


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "id": hashlib.sha256(("md:" + text).encode()).hexdigest()[:8],
            "metadata": {}, "source": dedent(text).strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "id": hashlib.sha256(("code:" + text).encode()).hexdigest()[:8], "metadata": {},
            "execution_count": None, "outputs": [],
            "source": dedent(text).strip().splitlines(keepends=True)}


def notebook(spec: dict) -> dict:
    method = spec["name"]
    causal = spec["causal"]
    cells = [
        markdown(f"""
        # Gap filling {spec['number'] - 5}: {spec['title']}

        This notebook investigates the **{method}** implementation in
        stratflow. It uses **simulated FX spot, FX volatility, equity,
        equity volatility and bond prices**, creates controlled missing-value
        intervals, measures reconstruction error and visualises results with
        Seaborn. No real market-data claims are made.

        **Causal / live-safe:** {causal}

        **Important:** Detection on filled data can suppress volatility and
        introduce synthetic patterns. Preserve the original missing-value mask.
        """),
        markdown(f"""
        ## 1. Intuition and appropriate use

        {spec['intuition']}

        **Finance use case:** {spec['use_case']}

        **Conceptual implementation:** {spec['equation']}

        **Parameters / constraints:** {spec['parameters']}
        """),
        code("""
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import matplotlib.pyplot as plt
        from dataclasses import replace

        from stratflow.config import GapFillingSettings
        from stratflow.gap_filling import create_gap_filler
        from stratflow.market_scenarios import MARKET_CASES, generate_market_case

        sns.set_theme(style="whitegrid")
        rng = np.random.default_rng(2026)
        """),
        markdown("""
        ## 2. Create controlled missing values

        We retain the original simulated truth so errors can be measured. For
        live data, missing values have no known true value and such an evaluation
        is impossible without independent reference quotes.

        We omit the first observation from our missing-value candidate set: a
        causal method cannot reconstruct the beginning of a series without
        historical observations.
        """),
        code("""
        scenario = generate_market_case("fx_spot", n=420, seed=101)
        original = scenario.level.copy()
        masked = original.copy()
        missing_idx = rng.choice(np.arange(1, len(masked)-1), size=45, replace=False)
        masked.iloc[missing_idx] = np.nan
        print("Asset:", scenario.title, "Injected missing:", masked.isna().sum())
        """),
        markdown(f"""
        ## 3. Apply the {spec['title']} algorithm

        The production implementation is obtained from the **gap filler
        factory**, so the exact same code path can be selected in the CLI,
        Streamlit or a LangGraph workflow. The factory refuses retrospective
        algorithms unless `allow_lookahead=True` is explicitly specified.
        """),
        code(f"""
        METHOD = "{method}"
        config = GapFillingSettings(
            enabled=True, method=METHOD, allow_lookahead={not causal!s},
            window=10, kalman_process_var=1e-4, kalman_measurement_var=1e-2,
            min_training_rows=20,
        )
        filler = create_gap_filler(config)
        result = filler.fill(masked)
        reconstructed = result.filled
        print("Causal:", result.causal, "Filled:", result.n_filled,
              "Unresolved:", result.n_unresolved)
        assert reconstructed.loc[~result.missing_mask].equals(original.loc[~result.missing_mask])
        """),
        markdown("""
        ## 4. Visual comparison

        The orange dots indicate *imputed* points, not real prices. Study
        whether the filled curve introduces suspiciously smooth stretches or
        abrupt changes at the beginning/end of a missing interval.
        """),
        code("""
        fig, ax = plt.subplots(figsize=(13, 4))
        sns.lineplot(x=original.index, y=original.to_numpy(), ax=ax,
                     color="grey", label="Original truth", alpha=0.65)
        sns.lineplot(x=reconstructed.index, y=reconstructed.to_numpy(), ax=ax,
                     color="teal", label="Reconstruction")
        ax.scatter(reconstructed.index[missing_idx], reconstructed.iloc[missing_idx],
                   color="darkorange", s=26, label="Filled positions", zorder=4)
        ax.legend()
        ax.set_title(f"Simulated EUR/USD FX spot: {METHOD}")
        plt.tight_layout()
        plt.show()
        """),
        markdown("""
        ## 5. Quantify reconstruction accuracy

        **MAE** is the average absolute error at intentionally removed points.
        **RMSE** penalises large mistakes more strongly. A low value means
        reconstructed observations resemble simulated ground truth; it does
        **not** imply good anomaly detection performance or causal validity.
        """),
        code("""
        evaluated = reconstructed.iloc[missing_idx].notna()
        actual = original.iloc[missing_idx][evaluated]
        predicted = reconstructed.iloc[missing_idx][evaluated]
        errors = (actual - predicted).to_numpy(dtype=float)
        print("MAE", np.mean(np.abs(errors)),
              "RMSE", np.sqrt(np.mean(errors ** 2)),
              "coverage", len(predicted) / len(missing_idx))
        """),
        markdown("""
        ## 6. Compare five financial instruments

        Methods should be assessed separately for FX spot, implied volatility,
        equity spot, equity implied volatility and bond prices. Their dynamics
        differ, so a single method can work well for one and poorly for another.
        """),
        code("""
        rows = []
        for kind in MARKET_CASES:
            market = generate_market_case(kind, n=420, seed=103)
            clean = market.level
            damaged = clean.copy()
            indices = np.random.default_rng(5).choice(
                np.arange(1, len(clean)-1), size=42, replace=False)
            damaged.iloc[indices] = np.nan
            output = create_gap_filler(config).fill(damaged)
            usable = output.filled.iloc[indices].notna()
            error = (output.filled.iloc[indices][usable] -
                     clean.iloc[indices][usable]).to_numpy()
            rows.append({"market": kind, "MAE": float(np.abs(error).mean()),
                         "RMSE": float(np.sqrt(np.mean(error**2))),
                         "coverage": float(usable.mean())})
        comparison = pd.DataFrame(rows)
        display(comparison)
        fig, ax = plt.subplots(figsize=(9, 3.5))
        sns.barplot(data=comparison, x="market", y="MAE", ax=ax)
        ax.tick_params(axis="x", rotation=25)
        plt.tight_layout()
        plt.show()
        """),
        markdown(f"""
        ## 7. Interpretation, risks and research tasks

        - **Strength:** {spec['intuition']}
        - **Causality:** {('This method can run online using prior observations.' if causal else
                          'Uses future observations: suitable only for retrospective cleaning.') }
        - **Check extremes:** Does the method suppress or create suspicious
          jumps immediately adjacent to missing windows?
        - **Compare gap sizes:** Repeat the exercise with 1-, 3- and 10-day
          blocks rather than randomly scattered observations.
        - **Validate anomaly impact:** Score the original, gapped/repaired and
          clean reference signals separately. Avoid training/evaluating on
          values imputed using future information.

        **Next experiment:** Change the missing rate, method parameters and
        market volatility regime, then compare MAE/RMSE and anomaly recall.
        """),
    ]
    return {
        "cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        }, "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in METHODS:
        path = OUT / f"{spec['number']:02d}_gap_{spec['name']}.ipynb"
        path.write_text(json.dumps(notebook(spec), indent=2), encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
