> **v0.17 notice:** The old **RL construction** experiment tab was retired in v0.17.0. Train policies with `stratflow_rl --help` or notebooks and use them in **Time-Series Construction**. See [workspace migration](WORKSPACES_0.17.0.md).

# Optional RL for time-series construction

## Scope

`stratflow` v0.9 adds an auditable *contextual-bandit* research prototype. **RAG is not required**. A caller chooses one anomaly-state feature source:

| Mode | Feature source | Required external services |
|---|---|---|
| `none` | no anomaly scores | none |
| `statistical` | causal rolling Z-score, existing detector | none |
| `ml` | Isolation Forest / LOF, existing detector | none |
| `vector` | numeric window embeddings with local NumPy retrieval | none; no LLM |
| `rag` | existing historical-window RAG service | installed LangGraph; optional vector DB; no LLM generation |
| `proxy_rag` | proxy-adjusted historical retrieval | LangGraph and **aligned** index/basket data |

The anomaly feature is **advisory**. The selected deterministic gap-filling method supplies the numerical replacement. LLMs can explain decisions separately but should never invent financial levels.

## Training workflow

1. Use a sufficiently long complete market series with a known point-in-time calendar and asset conventions.
2. Split observations chronologically into training (60%), validation (20%) and test (20%). Purge overlapping examples for real research.
3. Simulate missing observations inside each split. **The policy sees only the past and the masked gap**, never the true value or future observations.
4. Build a numerical feature vector: gap length, recent volatility and momentum, abnormal recent returns, and optional anomaly-detector severity.
5. Select a legal action: forward fill, causal rolling median, or causal Kalman filter. Future-looking interpolation and ML fills are allowed only in a separate retrospective research mode.
6. Calculate each training reward against the hidden complete values. Only the chosen action's reward updates LinUCB; the holdout set never updates the policy.
7. Compare with forward fill, rolling median, Kalman and a supervised policy selector on untouched test instruments/periods. Freeze the policy before approval.

**Reward:** negative normalised mean absolute reconstruction error minus a penalty for return-path distortion. This *demonstration reward is insufficient for production Market Risk*. Add protected-event preservation, VaR/ES / volatility distortion, source confidence, constraint and review costs; calibrate weights through model validation.

## Install and run (Conda Python 3.11)

```bash
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting]'

# Numerical RL does not need Ollama, Gymnasium or Stable-Baselines3
stratflow_rl --detector statistical --episodes 80
stratflow_rl --detector ml --episodes 15
stratflow_rl --detector none --episodes 80

# Optional Gymnasium/PPO research (not needed for LinUCB)
python -m pip install -e '.[rl]'
python -m jupyter lab notebooks
```

The CLI saves the validated JSON-format policy by default to `~/stratflow/data/rl_bandit_policy.json` (or `STRATFLOW_HOME` if configured). Training is performed on seeded **synthetic** market series, never live inputs. Reports show separate policy and forward-fill test errors, including when RL underperforms.

## Use a saved policy for construction

```python
from stratflow.config import load_app_config
from stratflow.services import TimeSeriesConstructionService

config = load_app_config()
result = TimeSeriesConstructionService(config).run(
    series_with_prices, gap_method="rl",
    inject_missing_fraction=0, frequency="Original",
    rl_anomaly_method="statistical",  # "none", "ml", "rag" also supported
)
print(result.repaired, result.metrics["rl_decisions"])
```

Use the Streamlit **RL construction** tab to train/save a policy, then select **`rl`** in the Time-series contraction gap-method selector. A policy trained with causal actions cannot be used with future-dependent actions. Missing leading observations or fewer than 30 valid prior observations remain unresolved and require review.

## Notebook guide

- `17_rl_architecture_optional_detectors.ipynb`: the feature-state pipeline, leakage controls and optional statistical/ML/RAG detectors.
- `18_rl_contextual_bandit_training.ipynb`: LinUCB, training rewards, policy save/load, baseline visualisation.
- `19_rl_validation_drift_and_ablation.ipynb`: regimes, drift, feature ablation, holdout error and risk caveats.
- `20_rl_gymnasium_ppo_optional.ipynb`: optional Gymnasium API + guarded PPO tutorial; requires `[rl]`. The adapter is **a bandit-as-Gym demonstration, not a fully sequential market simulator**.

The notebook report generator automatically discovers all 20 notebooks:

```bash
python scripts/build_methodology_report.py --pattern '1[789]*.ipynb' --format both --execute
python scripts/build_methodology_report.py --format both --execute
```

## Model risk, operational guardrails and limitations

- Preserve every original observed value; do not silently overwrite genuine market moves. Separate *anomaly investigation* from *missing-data reconstruction*.
- Enforce causal operation for live data. Avoid temporal leakage in feature computation and benchmark alignment. Apply corporate-action and calendar rules separately.
- Missingness in real markets is often **not random**; synthetic masking alone is not representative. Evaluate stale ticks, multi-day outages, illiquid instruments, holiday calendars, and crisis periods.
- A contextual bandit can be worse than fixed forward fill. Do not promote based on training reward or cherry-picked examples. Repeat across seeds, risk measures and instruments.
- Track policy version, input source IDs, detector and parameters, action, reconstruction confidence and analyst overrides.
- Monitor input missingness, anomaly-score distribution, action distribution, reward proxies, delayed ground-truth corrections and downstream volatility/VaR/ES. Drift indicates an investigation need, not proof of performance loss.
- RAG introduces reference-corpus drift, historical window overlap, retrieval-time leakage risks and overhead; validate via independent ablation before enabling it.
- An escalation/refusal action, sequential action-dependent state simulation, uncertainty calibration and versioned policy approval must be added before production usage.
