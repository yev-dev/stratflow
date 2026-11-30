> **v0.17 notice:** The older **Anomaly RAG** Streamlit tab has been consolidated into **Anomaly Detection** as of v0.17.0. See [workspace migration](WORKSPACES_0.17.0.md).

# Instruction-Driven Anomaly Detection RAG

This module extends `stratflow` with a **reproducible, numeric vector retrieval
workflow** controlled by a validated instruction schema. The same engine runs
from `stratflow_batch`, `stratflow --rag-anomaly`, Streamlit's **Anomaly RAG** tab and
Python. It does not replace or modify the existing statistical/ML detectors.

For the equity-vs-index and weighted proxy-basket extension (including
`proxy_mode`, `proxy_weights` and training-only beta), see
[Proxy-aware RAG validation](PROXY_RAG_VALIDATION.md).

## 1. Purpose and scope

Identify unusual subsequences of market-data observations by retrieving similar
historical subsequences, measuring novelty against them, and explaining the
results with audit-ready evidence. A flag is an **investigation candidate**;
novelty cannot distinguish a bad quote, a legitimate news shock, a stale price,
an unadjusted corporate action, or a genuine market regime change.

The RAG *retrieval corpus* in this workflow consists of historical **numeric
time-series windows**, not unstructured document chunks. The independent Data
Insights processor handles PDF/DOCX/CSV/Markdown retrieval. A document-based
explanation could be added later as a second evidence source, but documentation
RAG and time-series vector RAG are separate here to avoid misleading provenance.

## 2. Structured instructions

`llm_config/anomaly_instructions.yaml` provides version-controlled research
templates. Every template has a name, title, description, parameter mapping and
natural-language instruction. There are eight examples:

| Template | Data and rationale | Metric |
| --- | --- | --- |
| `hourly_contextual` | 168 hourly observations (one week, *if* complete hourly sampling), 24h recency weighting | Contextual |
| `fx_spot` | EUR/USD transformed log returns, short-term bad-tick review | Contextual |
| `fx_volatility` | FX ATM implied-vol differences, changed dispersion/trend | Collective |
| `equity_prices` | Equity adjusted-price log returns, corporate-action checks | Contextual |
| `equity_volatility` | Equity ATM volatility differences, regime changes | Collective |
| `bond_prices` | Bond price differences and valuation/quote conventions | Point |
| `equity_proxy_index` | Equity log return unexplained by a single SP500-style benchmark | Point, proxy residual |
| `equity_proxy_basket` | Equity log return unexplained by weighted SP500/TECH/SECTOR indexes | Point, proxy residual |

Edit or supply the following block via CLI `--prompt`, `--prompt-file`, the
dashboard textarea or the `instructions` field of a batch job:

```text
[ANOMALY_DETECTION_PARAMETERS]
- window_size: 168
- metric_type: contextual
- z_score_threshold: 3.0
- top_k_similar_windows: 4
- temporal_weighting: exponential_decay(half_life=24h)
- proxy_mode: none
- proxy_weights:
- instruction: Compare incoming target subsequences against their retrieved
  historical analogues. List possible explanations and validation checks.
```

The parser rejects unknown parameters, duplicate keys, invalid metrics,
out-of-range thresholds, and arbitrary expressions. It **does not evaluate
Python** from the instruction block. A *plain-text custom prompt* may be used
without the header; it replaces only the narrative `instruction`, preserving
all numeric controls from the selected template. Batch jobs may also provide
`parameters` overrides, which are validated against the same dataclass.

The optional LiteLLM narrative uses model-specific provider selection from the
existing client factory. Model responses cannot change the numeric scores,
classification flags, feature construction or calibrated threshold.

## 3. Graph and numerical methodology

LangGraph performs the following deterministic nodes in order:

1. `validate_split`: validate finite unique timestamped observations. Split
   chronologically into reference (60%), calibration (20%), monitor (20%).
2. `index_reference`: fit a robust median/MAD encoder on **reference only**;
   create sliding windows and persist their vectors in the selected vector
   backend. Every vector has source start/end timestamps.
3. `calibrate_novelty`: score all calibration target windows against the
   reference-only index; compute median and robust spread of novelty scores.
4. `retrieve_target`: score monitoring windows without admitting their own or
   later windows into the reference. Preserve top-k matched historic windows.
5. `drift_and_validation`: compare reference and monitoring distributions,
   embeddings, alert rates and optional reviewed/synthetic labels.
6. `explain_evidence`: generate a deterministic summary or ask the configured
   LiteLLM client to explain evidence with explicit limitations.

### Numeric window representations

After median/MAD scaling trained on reference data:

- **Contextual:** all window coordinates (retains the full shape and amplitude).
- **Point:** last scaled observation and last one-period change; short-term
  behavior, not a multivariate valuation model.
- **Collective:** scaled window mean, standard deviation, net change and
  maximum one-step absolute change; compresses the regime signature.

The vector store selects the k nearest training windows using Euclidean
distance in the original feature space (NumPy exact or Qdrant). For a target
at time `t`, historic neighbor `i` has distance `d_i` and age in hours
`a_i = t - historical_end_i`. For `exponential_decay(half_life=H)`:

\[
w_i = \frac{\exp(-\ln(2) a_i/H)}{\sum_j \exp(-\ln(2) a_j/H)}
\]

For `temporal_weighting=none`, each neighbor has weight `1/k`. Recency weights
are numerically normalised using a log-weight shift to avoid underflow. The
novelty score is:

\[
S_t = \frac{\sum_{i=1}^{k} w_i\,d_i}{\sqrt{D}}
\]

where `D` is feature dimension. On the calibration segment, find the median
`m` and robust spread `r = max(1.4826 MAD, 0.1 std, 1e-9)`. The threshold
decision on monitoring observations is:

\[
Z_t=\frac{S_t-m}{r};\qquad \mathrm{alert}_t = (Z_t > z_{threshold})
\]

**Important:** `Z=3` is a *robust standardized novelty* threshold, **not** an
assumed Gaussian three-sigma guarantee. Overlapping windows make scores
dependent, and the kNN reference distribution may be multimodal. Calibrate
against reviewed false positives per instrument, data cadence and regime.

The 24h half-life only has the intuitive one-day meaning when timestamps are
accurate. It is not appropriate to interpret 168 *daily* observations as one
week of hourly data. Avoid automatically interpolating missing hours without
recording the imputation decision.

## 4. CLI execution and report artefacts

```bash
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting]'
stratflow --init-home

# Explore the library (no Ollama required)
stratflow_batch --list-templates
stratflow --list-anomaly-templates

# One profile against hourly synthetic data
stratflow_batch --template hourly_contextual --demo-case hourly_contextual \
  --validate-synthetic-labels

# Same method from the main CLI
stratflow --rag-anomaly --anomaly-template fx_spot --demo-case fx_spot \
  --validate-synthetic-labels

# Custom parameter block read from a UTF-8 file
stratflow_batch --template fx_spot --csv market_data.csv \
  --prompt-file instructions.txt

# Batch processing with all eight templates
stratflow_batch --jobs config/anomaly_batch_example.yaml

# Optional local Ollama explanation, never used for numeric scoring
stratflow_batch --template fx_spot --demo-case fx_spot --llm \
  --provider ollama --model ollama_chat/llama3.2
```

Default files are written to **`~/stratflow/reports/anomaly_rag/`**:

- `JOB_ID.json`: full scores, template, numeric parameters, validation,
  warnings, retrieved windows and explanation.
- `JOB_ID.csv`: timestamped monitoring values, raw retrieval scores,
  calibrated novelty z scores and alert flags.
- `JOB_ID.md`: reproducible methodology and validation narrative.
- Every JSON and manifest records a SHA-256 fingerprint of the exact
  parameters and narrative instruction used, supporting review and reproducibility.
- `manifest.json`: batch job status, errors and output filenames.

An explicit `--output-dir` changes the batch CLI output location; the main CLI
uses `--rag-report-dir`. Batch execution continues across independent job
failures and returns a nonzero exit status if any job fails. Job IDs are
restricted to safe filenames, and duplicate IDs fail before writing.

Example YAML:

```yaml
jobs:
  - id: fx_bad_ticks
    template: fx_spot
    csv: /path/to/eurusd_returns.csv
    parameters:
      window_size: 30
      z_score_threshold: 2.8
    instructions: |
      Compare historical analogues and state what external evidence is missing.
  - id: bond_valuation
    template: bond_prices
    series_id: bond_price_changes
```

Each job must specify exactly **one** `csv`, `series_id`, or `demo_case`.
CSV expects timestamp and `value` columns by default, configurable with
`date_col`/`value_col`. In Streamlit, CSV paths in batch YAML must be beneath
`~/stratflow/uploads/` for safety; CLI may use arbitrary explicitly supplied
paths. `validate_synthetic_labels` is meaningful for seeded demos only.

The **Anomaly RAG** dashboard tab contains the same template and parameter
block editor, data source selector, model options, score charts, validation
metrics, retrieved analogues and report downloads. A dedicated batch expander
accepts the same job-list YAML and stores output under
`~/stratflow/reports/anomaly_rag_batch/`.

## 5. Performance monitoring and validation gates

1. **Input controls:** reject duplicate, missing, nonfinite timestamps/values;
   check frequency, time zones, market holidays and price transformations.
2. **Leakage controls:** reference vectors and normalisation are fitted only
   from training. Calibration is after training; monitoring is after both.
   All retrieved neighbor end times must be earlier than each target time.
3. **Feature drift:** compare reference/monitoring raw-data PSI, descriptive
   KS statistic, missingness rates and full-space embedding centroid shift.
4. **Alert drift:** compare monitored alert fraction to calibration exceedance
   fraction; flag unexpected alerts where calibration had none.
5. **Reviewed outcomes:** with labels, report precision, recall, F1 and
   false-positive rate. Calculate event-level rather than only window-level
   outcomes in real operations because overlapping windows inflate counts.
6. **Recalibration approval:** fix parameters before validation holdout. Record
   input source, template revision, software environment and model version;
   require an independent holdout after template comparison and retuning.
   The report groups **consecutive flagged windows into alert episodes**;
   a single injected shock may affect many overlapping windows. Review
   event-level evidence and do not treat every flagged window as a unique fault.
7. **LLM evaluation:** separately test source faithfulness and hallucination,
   prompt-injection resilience, missing-data disclaimers, provider changes,
   request failures and context limits. Treat free-form model descriptions as
   non-authoritative, not operational remediation instructions.

The built-in `DriftMonitor` emits PSI, KS, alert-rate and embedding drift
metrics with *research-only example thresholds*. KS p-values assume
independence and are not directly valid for serially correlated price data;
consider block bootstrap when a formal inference is required. Monitoring
warnings require expert review rather than silent adaptive retraining.

### Reproducible notebook and consolidated documentation

```bash
python scripts/build_rag_anomaly_notebooks.py
python -m jupyter lab notebooks
python scripts/build_methodology_report.py --format both --execute
```

Notebooks **14** and **15** independently demonstrate template parsing,
retrieval, recency weighting, synthetic labels, validation and drift, with
Seaborn plots. The shared report generator executes them and consolidates the
current Markdown/code/figures into up-to-date Word/PDF documents under
`~/stratflow/reports`. This avoids manual duplication of charts or narrative.
