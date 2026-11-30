## 25 · StratFlow LLM-guided Time-Series Construction

[25_stratflow_llm_construction.ipynb](25_stratflow_llm_construction.ipynb) walks through
multi-vendor QA, read-only ReAct recommendations, the two human approval gates,
SQLite persistence and before/after visualisation. The executed lesson uses an
injected scripted client and works offline; in the application the selected
LiteLLM provider/model is used by the LangGraph workflow. Conda environment:
`start_flow`.

---

# Financial market anomaly detection notebooks

The **first five notebooks** use reproducible scenarios shared with the pytest
fixtures. Every notebook generates known synthetic bad ticks, plots price or
volatility levels and transformed changes, compares three detectors, and
investigates historical neighbours using Qdrant **in-memory**. They also
demonstrate LOF and have an optional Ollama explanation cell, disabled by default.

All five notebooks use the project's shared **Seaborn/Matplotlib** plotting
functions, matching the Streamlit dashboard charts.

| Notebook | Original series | Detector input |
| --- | --- | --- |
| `01_fx_spot_prices.ipynb` | EUR/USD spot | Log returns |
| `02_fx_implied_volatility.ipynb` | EUR/USD ATM implied vol | Volatility-point changes |
| `03_equity_prices.ipynb` | Equity price | Log returns |
| `04_equity_implied_volatility.ipynb` | Equity ATM implied vol | Volatility-point changes |
| `05_bond_prices.ipynb` | Fixed-coupon bond price | Price-point changes |

## Gap-filling research notebooks (06–11)

The **next six notebooks** each demonstrate a different imputation algorithm,
including its assumptions, mathematical or statistical intuition, implementation
through the package factory, simulation setup, and failure modes. Each uses
all five market scenarios (FX spot, FX volatility, equity, equity volatility,
bond) and seeded artificial gaps with known true values; **Seaborn** charts
display masked, repaired, and original data plus reconstruction errors.

| Notebook | Method | Temporal behaviour |
| --- | --- | --- |
| `06_gap_forward_fill.ipynb` | Carry last observed quote | Causal, flat-period bias |
| `07_gap_linear.ipynb` | Position-based linear interpolation | Retrospective, uses right endpoint |
| `08_gap_time.ipynb` | Elapsed-time interpolation | Retrospective, handles irregular intervals |
| `09_gap_rolling_median.ipynb` | Median of previous observations | Causal, robust to brief spikes |
| `10_gap_kalman.ipynb` | Kalman random-walk filter | Causal, tuned process/measurement variances |
| `11_gap_random_forest.ipynb` | Supervised time/lag regression | Retrospective, requires enough observations |

**Lookahead warning:** linear interpolation, elapsed-time interpolation, and
random forests can use data from after the missing timestamp. Their apparent
accuracy in retrospective samples does **not** imply they are suitable for live
market monitoring or a historical strategy backtest without leakage controls.

## Embedding geometry and ongoing monitoring

| Notebook | Study | Key validation |
| --- | --- | --- |
| `12_embedding_anomaly_3d.ipynb` | Interactive Plotly 3D and static scientific projection | Reference-only PCA, kNN geometry, true-dimensional distances and limitations |
| `13_monitoring_validation.ipynb` | PSI, KS, labelled accuracy, missingness, embedding drift and walk-forward behaviour | Method assumptions, research thresholds, label requirements, review controls |
| `14_anomaly_rag_instruction_templates.ipynb` | Editable structured prompt library, 168-hour contextual retrieval, temporal weighting and calibrated novelty | No lookahead, reviewed synthetic shocks, limitation of raw kNN |
| `15_anomaly_rag_drift_validation.ipynb` | Baseline, shifted distribution, weighted vs unweighted retrieval | PSI/KS, embedding drift, precision/recall, operational controls |
| `16_equity_proxy_rag.ipynb` | Stock versus SP500 and weighted SP500/TECH/SECTOR index basket using historical residual RAG | Beta-fit chronology, equity-only vs common market jumps, false positives, proxy model risk |

Notebook 12 includes a static 3D plot so the report generator can insert it
in Word and PDF without requiring a browser. Notebook 13 contains simulated
market regime changes and Seaborn monitoring charts.

## Open

```bash
cd stratflow
conda env create -f environment.yml
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting]'
python -m jupyter lab notebooks
```

The notebooks contain no proprietary market data, API keys, or mandatory
external model calls. Rerun each cell from top to bottom. You can regenerate
the first five with `python scripts/build_notebooks.py`, and the gap-study
notebooks with `python scripts/build_gap_notebooks.py`.
Generate notebooks 12–13 with `python scripts/build_advanced_notebooks.py` and
14–15 with `python scripts/build_rag_anomaly_notebooks.py`, and the proxy
study with `python scripts/build_proxy_rag_notebook.py`.

The methodology consolidation command re-executes the studies and includes
the current narrative, code, validation figures and outputs automatically:

```bash
python scripts/build_methodology_report.py --format both --execute
```

See [methodology and monitoring guidance](../docs/METHODOLOGY_VALIDATION.md).
For the instruction-controlled retrieval method, see
[Anomaly RAG validation](../docs/ANOMALY_RAG_VALIDATION.md).
See [proxy-aware methodology](../docs/PROXY_RAG_VALIDATION.md) for how to use
the index/basket prompt fields and evaluate common market events.

For notebook execution tests, install `.[dev]` and run `make test-notebooks`.
Ordinary `pytest` validates notebook structure but skips kernel execution.

## Reinforcement learning research (17–20)

Notebook 17 introduces the training architecture and compares optional anomaly
features (`none`, `statistical`, `ml`, `vector`, `rag`, `proxy_rag`). Notebook 18
trains an inspectable causal LinUCB contextual bandit; notebook 19 assesses
chronological validation, drift and detector ablation. Notebook 20 explains
optional Gymnasium/PPO integration (`pip install -e '.[rl]'`).

Regenerate these notebooks without manually editing their figures:

```bash
python scripts/build_rl_notebooks.py
python scripts/build_methodology_report.py --pattern '1[789]*.ipynb' --format both --execute
```

See [RL training and model-risk guidance](../docs/RL_TIME_SERIES_CONSTRUCTION.md).

## Beginner-friendly RL walkthrough (21)

Open [`21_rl_for_time_series_beginners.ipynb`](21_rl_for_time_series_beginners.ipynb) first if you're new to reinforcement learning. It is a self-contained, fully executed tutorial requiring only NumPy, pandas and Matplotlib (scikit-learn is optional for the anomaly example). It **does not use Ollama, Qdrant, LangGraph or an LLM**.

It covers:

- A plotted equity-price gap, three causal reconstruction candidates and their errors.
- The meaning of agent, state, action, reward, policy and exploration.
- A small epsilon-greedy contextual bandit with a readable learned reward table.
- Holdout comparison against fixed forward-fill, trend and index-proxy strategies.
- A *proxy relationship break* stress test showing that a trained policy can fail under drift.
- Statistical and ML anomaly detection as optional policy features; RAG as a later opt-in feature source.
- How to move from this simple teaching policy to the project's LinUCB service.

The example training results are synthetic and must not be treated as evidence of real market performance. The notebook includes the executed charts and tables already, but is designed for you to experiment with the code:

```bash
conda activate start_flow
python -m jupyter lab notebooks/21_rl_for_time_series_beginners.ipynb
```

To rebuild the tutorial from its maintained source generator (including its written lessons and figures):

```bash
python scripts/build_rl_beginner_notebook.py
```

The generator recreates the notebook without outputs. Open and **Run All** to refresh the plotted results, or run it through `nbclient`. For advanced experiments, continue to notebooks 17–20.


## Persistent vendor-selection workflow (22)

[`22_persisted_time_series_construction.ipynb`](22_persisted_time_series_construction.ipynb)
is a reproducible, standalone lesson in a persisted **two human approvals**
workflow for Reuters/Bloomberg-style synthetic candidates. It visualises
vendor quality, shows fallback provenance, reconstructs a chosen series,
compares before/after statistical measures, exports the Excel audit report and
resumes the stored SQLite run in a separate service context.

```bash
conda activate start_flow
python scripts/build_construction_notebook.py
python -m jupyter lab notebooks/22_persisted_time_series_construction.ipynb
```

The LLM is disabled by default and the notebook works without Ollama.


## Specialist agents and workflow handoffs (23)

[`23_specialist_agents_langgraph.ipynb`](23_specialist_agents_langgraph.ipynb)
introduces the six YAML-defined specialist agents, allowlisted tools,
short handoff state, SQLite run records and opt-in LiteLLM reasoning. It includes
a runnable **quality_then_repair** chain with no model calls; ensure the base
Python 3.11 environment and LangGraph checkpoint dependency are installed.

## Hybrid LangGraph agent workflows, HITL and feedback (24)

[`24_hybrid_agent_approval_and_feedback.ipynb`](24_hybrid_agent_approval_and_feedback.ipynb)
explains agent roles and tool allowlists, deterministic versus agentic routing,
durable SQLite human approvals, independent verification and offline feedback.
The offline SQLite section runs without LangGraph or an LLM. The live checkpoint
example is disabled by default and can be enabled after installing the complete
Python 3.11 environment. Regenerate it with
`python scripts/build_agent_hitl_notebook.py`.

## 27 · Document Intelligence shared service

[`27_document_intelligence_jupyter_excel.ipynb`](27_document_intelligence_jupyter_excel.ipynb) demonstrates an **offline, SQLite-backed document library** through the portable core, semantic retrieval, a separate reference collection, index maintenance, and the same data through the Excel-facing Python API. An optional live LiteLLM RAG question is disabled by default. The notebook runs independently of Streamlit and uses no external model credentials.
