> **v0.17 notice:** The prior Anomaly RAG tab is now part of the single **Anomaly Detection** workspace. See [workspace migration](WORKSPACES_0.17.0.md).

# Proxy-aware anomaly detection RAG — equity versus index benchmarks

## Goal

An unusually large stock return is not necessarily a bad quote. A 6% market-wide
sell-off can explain a 7% fall in a high-beta equity. Detect the *unexplained*
component by comparing the stock with one index or a user-defined index basket,
then use historical **numeric vector RAG** to assess whether the unexplained
pattern is unusual.

This is a deterministic research method, not an LLM classifier. Optional
LiteLLM/Ollama only explains already-calculated evidence.

## Model and training protocol

Inputs are **price levels**, positive and exactly timestamp-aligned (no
interpolation or future filling). For a target stock `P_t` and indexes
`I_{j,t}`, compute daily log returns `r_t` and `x_{j,t}`:

1. User-supplied positive basket weights `w_j` are normalised so they sum to 1.
2. The basket return is `b_t = sum_j w_j x_{j,t}`.
3. Fit `r_t = alpha + beta * b_t + epsilon_t` by OLS using **training only**
   (first 60% of return observations with the default profile).
4. Freeze `alpha` and `beta` and calculate residuals for the entire history:
   `epsilon_t = r_t - (alpha + beta * b_t)`.
5. Build vector windows from **training-only residuals** and index them in the
   existing NumPy or Qdrant store. `metric_type` chooses contextual, point or
   collective features. Never add calibration or monitored windows to this
   reference index during the run.
6. Retrieve the `top_k_similar_windows` closest historical residual windows for
   the **later calibration** period. Calibrate robust novelty scores using its
   median, MAD and numeric stability floor.
7. Retrieve nearest residual windows for **monitoring** and flag a window when
   `novelty_z > z_score_threshold`. Group overlapping flags into alert episodes.
8. Report `target_return`, `basket_return`, `expected_return`, residual value,
   novelty scores, historical neighbors, fitted `alpha/beta`, weights,
   reference end date and validation/drift warnings. Diagnostic-only monitoring
   beta, relative beta change, tracking-error volatility ratio and correlations
   are reported without feeding future observations back into alert decisions.

The model fits a **single regression factor** (the weighted basket), not a
multi-factor regression with separate beta per index. Future improvements may
introduce robust regression, recursive beta, factor-specific beta and rolling
validation. All current calibration is out-of-training and chronological.

## Prompt instruction structure

The same validated block runs in the Anomaly RAG tab, batch CLI and service
factory. A custom prompt cannot run code or change numeric classifications:

```text
[ANOMALY_DETECTION_PARAMETERS]
- window_size: 20
- metric_type: point
- z_score_threshold: 3.0
- top_k_similar_windows: 4
- temporal_weighting: none
- proxy_mode: basket
- proxy_weights: SP500=0.50,TECH=0.35,SECTOR=0.15
- instruction: Assess the equity's unexplained return versus its index basket.
  Compare historical residual windows and check index coverage, dividends,
  corporate actions, trading calendar and proxy beta drift.
```

Use `proxy_mode: single` and `proxy_weights: SP500=1.0` for one index.
`proxy_mode: none` retains the original univariate Anomaly RAG method.

## Executable scenarios

From the project root with the `stratflow` Conda environment activated:

```bash
# Eight batch jobs, including the equity/index and weighted-basket examples.
stratflow_batch --jobs config/anomaly_batch_example.yaml

# Synthetic basket and labelled quote anomalies.
stratflow_batch --template equity_proxy_basket --demo-case equity_proxy \
  --validate-synthetic-labels

# Synthetic single-market-index comparison.
stratflow_batch --template equity_proxy_index --demo-case equity_proxy \
  --validate-synthetic-labels

# Generate real CSV example files locally from the seeded data generator.
python scripts/generate_proxy_sample_data.py

# Run against sample CSVs using explicit proxy names.
stratflow_batch --template equity_proxy_basket --csv examples/equity_target.csv \
  --proxy-csv SP500=examples/SP500.csv \
  --proxy-csv TECH=examples/TECH.csv \
  --proxy-csv SECTOR=examples/SECTOR.csv

# Existing service factory supports all five implementations.
stratflow --detector proxy_rag
python -m streamlit run dashboard/app.py
```

For programmatic construction or processing:

```python
from stratflow.anomaly_rag.proxies import generate_equity_proxy_case
from stratflow.config import load_app_config
from stratflow.services import create_anomaly_service

cfg = load_app_config()
scenario = generate_equity_proxy_case()
service = create_anomaly_service("proxy_rag", cfg)
result = service.analyze(scenario.target, proxies=scenario.proxies,
                         known_labels=list(scenario.injected_timestamps))
print(result.summary)
```

The same `create_anomaly_service()` factory accepts `statistical`, `vector`,
`ml`, `rag` and `proxy_rag`. For the first four, pass a stationary transformed
series. For `proxy_rag`, pass positive **price levels** and matching proxy
price-level series. The Time-series contraction tab uses
`TimeSeriesConstructionService` to combine a gap-fill factory with an optional
detector from the shared anomaly-service factory; it never silently removes
flagged prices. A Python caller can use the identical service:

```python
from stratflow.services import TimeSeriesConstructionService

construction = TimeSeriesConstructionService(cfg).run(
    scenario.target, gap_method="forward_fill", frequency="Weekly (Friday)",
    anomaly_method="proxy_rag", anomaly_template="equity_proxy_basket",
    proxies=scenario.proxies,
)
print(construction.detection.summary["n_anomalies"])
```

## Benchmark data shipped with the project

`examples/equity_target.csv`, `examples/SP500.csv`, `examples/TECH.csv`,
`examples/SECTOR.csv` are reproducible synthetic files containing `date,value`.
`examples/validation_labels.csv` distinguishes **equity-only bad ticks** from
**common market moves**; it is used solely for post-hoc validation.

## Assumptions, limitations and operational validation

| Assumption | Risk if violated | Suggested control |
|---|---|---|
| Stock/index clocks align | Stale index or holiday quotes create residual spikes | Explicit timestamp alignment and trading calendars; reject mismatches |
| Same corporate-action convention | Splits/dividends masquerade as anomalies | Total-return or consistently adjusted price sources |
| Relatively stable beta | Style rotation changes the benchmark relationship | Monitor rolling beta, correlation and residual variance; approve re-fit |
| Benchmark basket is representative | Missing sector/style factors produce false alarms | Review benchmark universe, sector attribution and new factors |
| Historical residuals represent normal states | New volatility regimes or events trigger false positives | Drift PSI/KS, embedding centroid shift, alert-rate monitoring |
| Labels reflect true quote issues | Known event coverage and F1 estimates are biased | Independent vendor and market review; episode-based validation |

To validate beyond these simulations, test multiple instruments and market
regimes, inject controlled quote spikes, compare against plain univariate
detectors, compute event-level recall and alert rates, maintain a held-out
time period, monitor the frozen regression's performance, and obtain formal
model approval before automated downstream data corrections.

**Simulation acceptance scenario:** equity-specific quote spikes are typically
flagged; market-wide shocks explained by the basket should not be automatically
classified as bad equity ticks. This is a controlled example, not a guarantee
on unseen production data. Results and known-label metrics are in the generated
JSON/CSV/Markdown reports; consolidated methodology Word/PDF can be regenerated
from notebook outputs using `scripts/build_methodology_report.py`.
