# StratFlow — Agentic Quantitative Research & Market-Data Workflows


## Installation

```bash
conda env create -f environment.yml
conda activate strat_flow
python -m pip install -e ".[dev,notebooks,reporting,market_data]"
python -m streamlit run dashboard/app.py
```

`stratflow --help`, `stratflow_construct --help`, `stratflow_agents --help`,
`stratflow_batch --help`, and `stratflow_rl --help` provide command-line access.
Set personal secrets in `~/stratflow/.env`, or override the LiteLLM credentials
in the Streamlit sidebar (masked, session-only). The `config/base.yaml`, `dev.yaml`,
`data.yaml`, `uat.yaml` and `prod.yaml` profiles control defaults and model selection.

### GitHub Copilot authentication

GitHub Copilot models use LiteLLM's Copilot OAuth flow. This is separate from a
GitHub personal access token (PAT): a `GITHUB_TOKEN` beginning with `github_pat_`
or `ghp_` can authorize GitHub APIs, but cannot replace the Copilot OAuth login.
The Copilot OAuth token is cached locally by LiteLLM, normally at
`~/.config/litellm/github_copilot/access-token`.

Complete the one-time device login before selecting a Copilot model:

```bash
stratflow --github-login
```

After LiteLLM prints the device code, open the GitHub authorization page, enter
the code, and approve the request for the GitHub account that has Copilot access.
You can also use **Start GitHub Copilot device login** in the dashboard's
**LLM connection / credentials** controls.

Then refresh the provider model list and select an exact
`github_copilot/<model-id>` returned for the account. This connection verifies
GitHub Copilot entitlement and availability; it is not the same as repository or
GitHub API authorization. Do not add a PAT, password, or OAuth token to YAML.
Secret values remain in `~/stratflow/.env`, process environment variables, or
session-only dashboard overrides.

## Time-Series Construction (new design)

1. Upload multiple vendor CSVs (or use the standalone `time-series-test-harness`).
2. Run statistical/ML/numeric vector anomaly screening; RAG is optional.
3. Ask the selected model for a source recommendation from **aggregate metrics only**.
4. **Human gate 1:** approve a vendor priority; fallback quotes use the next approved source.
5. Ask the selected model for a permitted gap-filling recommendation; prepare an unapproved candidate.
6. Compare before/after charts, volatility and missing-data metrics; download Excel.
7. **Human gate 2:** approve or reject; publish to SQLite only after approval.

The graph agent can inspect allowlisted quantitative summaries, not raw prices,
and cannot overwrite observations or approve its own actions. LLM guidance can be
turned off without disabling construction. See the detailed
[Time-Series Construction workflow and API](docs/STRATFLOW_CONSTRUCTION_WORKFLOW.md).

### One-shot source screening from the CLI

```bash
stratflow_construct --llm --provider ollama --model ollama_chat/llama3.2 \
  start --asset EQUITY --file Bloomberg_SIM=examples/construction/Bloomberg_SIM.csv \
  --file Refinitiv_SIM=examples/construction/Refinitiv_SIM.csv --advise
# After reviewing the persisted quality report:
stratflow_construct approve-sources RUN_ID --sources Bloomberg_SIM Refinitiv_SIM --actor analyst
stratflow_construct --llm advise RUN_ID --stage gap_filling
stratflow_construct propose RUN_ID --method forward_fill
stratflow_construct review-final RUN_ID --actor analyst
```

**Migration note:** This release uses the new package name, CLI names and new default
`~/stratflow` app home. It deliberately does **not** delete or migrate the existing
`~/fin_ai` database automatically. Back up and copy it only after stopping the old
application, then update your private `.env` variable prefixes. The Conda env name
`start_flow` is intentional. See the migration section of the workflow guide.

---

# Detailed Time-Series Construction guide

Time-Series Construction is a governed workflow for combining market-data vendor
series, investigating quality, filling gaps and publishing a reviewed result. It is
not an automatic price-generation model: numerical services calculate evidence and
candidate values, while named analysts make both irreversible decisions.

The dashboard, `stratflow_construct` CLI, Python API and Jupyter notebooks use the
same persisted services and human gates.

## Design goals and trust boundaries

1. **Preserve observations.** Source CSV values are stored separately and approved
   gap fillers never change observed values. Reconstruction writes a distinct
   `proposed` series.
2. **Keep decisions explicit.** An advisor, LLM or trained RL policy can recommend,
   but cannot approve a source priority or publish a repaired series.
3. **Make fallback deterministic.** Sources are merged in analyst-approved priority
   using the first non-null observation. Vendors are never averaged.
4. **Persist resumable state.** Runs can survive process or dashboard restarts.
5. **Restrict agent knowledge and tools.** LLM mode receives compact aggregate QA
   evidence and registered action identifiers—not raw price arrays or source files.
6. **Retain audit evidence.** Decisions, actors, rationale, observations, proposals,
   lineage and model/tool actions are recorded in SQLite.
7. **Reject ambiguous execution.** Invalid methods, unknown tools, invalid template
   values and attempts to skip a gate fail without advancing the persisted stage.

```mermaid
flowchart LR
    ENTRY[Dashboard / CLI / Python / Jupyter] --> ORCH[ConstructionOrchestrator]
    ORCH --> GRAPH[ConstructionGraphEngine]
    GRAPH --> SERVICE[ConstructionWorkflowService]
    SERVICE --> QA[Candidate QA and anomaly detectors]
    SERVICE --> ADVISOR[Deterministic / LLM ReAct / trained RL advisor]
    SERVICE --> FILL[Registered gap fillers and proxy methods]
    SERVICE --> DB[(SQLite / DBStore)]
    ADVISOR --> |advisory summaries only| HUMAN1{Human gate 1}
    HUMAN1 --> |approved source priority| SERVICE
    FILL --> PROPOSAL[Unapproved candidate series]
    PROPOSAL --> HUMAN2{Human gate 2}
    HUMAN2 --> |approve| OUTPUT[Approved version]
    HUMAN2 --> |reject| FILL
```

## Key definitions

| Term | Definition |
|---|---|
| **Candidate source** | One uploaded vendor or feed series, validated and stored independently. |
| **Source priority** | Human-approved, ordered source names. At each timestamp, the first non-null source wins. |
| **Anomaly score** | A detector-specific score at an observation or sliding window. Higher values normally mean more unusual, but the scale is not directly comparable across detectors. |
| **Anomaly flag** | A binary detector result produced by comparing its anomaly score with a calibrated threshold. A flag is evidence for investigation, not proof of a bad quote. |
| **Quality score** | A 0–100 source-ranking heuristic that aggregates missing, stale-return and anomaly penalties using asset-class weights. It is not a vendor-accuracy guarantee. |
| **Per-source anomaly score history** | The stored time series of detector scores for each candidate source. It helps locate suspicious periods and compare behavior; it does not identify the economically correct price. |
| **Playbook** | A validated construction prompt plus machine-readable policy from `llm_config/prompts.yaml`. |
| **Construction action** | An allowlisted screening, source-selection, gap-filling or final-review action from `llm_config/construction_actions.yaml`. |
| **Workflow description** | Optional human context explaining the run's purpose. It is limited to 500 characters and persisted with the run. |
| **Recommendation** | Advisory output from deterministic logic, ReAct or RL. It never changes a gate by itself. |
| **Candidate/proposal** | A separately stored repaired series that has not received final approval. |
| **Lineage** | One record per selected timestamp identifying which approved vendor supplied the observation. |
| **Published output** | A distinct approved series ID created only after Human Gate 2. |

### Statistical anomaly score: calculation and components

For Time-Series Construction, the statistical detector operates on a derived
change series rather than directly on the price level.

1. **Input validation and transformation**
   - Source timestamps are sorted and duplicates, infinite values, and
     entirely missing series are rejected.
   - If all non-null source values are positive, the detector input is the
     adjacent simple return:

     $$
     r_t = \frac{x_t-x_{t-1}}{x_{t-1}}
     $$

   - Otherwise, for signed-level data, the input is the adjacent difference:

     $$
     d_t = x_t-x_{t-1}
     $$

   - Infinite differences are converted to missing values and missing return
     observations are removed before screening.

2. **History requirement and chronological split**

   Construction screening requires at least
   $\max(75, 3W)$ derived observations, where $W$ is the configured rolling
   window (`30` by default). The data is split chronologically, with no random
   shuffle:

   - reference/training: 60%;
   - calibration: next 20%;
   - monitoring: final 20%.

   The detector uses the reference period to establish the available history
   and never includes the point being scored in its own baseline.

3. **Causal rolling mean and standard deviation**

   Let $y_t$ be either $r_t$ or $d_t$. The baseline for timestamp $t$ uses only
   the preceding $W$ changes:

   $$
   H_t=\{y_{t-W},\ldots,y_{t-1}\}
   $$

   $$
   \mu_t=\operatorname{mean}(H_t)
   $$

   $$
   \sigma_t=\sqrt{\frac{1}{W}\sum_{i\in H_t}(y_i-\mu_t)^2}
   $$

   The implementation uses population standard deviation (`ddof=0`) and clips
   $\sigma_t$ to a minimum of $10^{-9}$ to prevent division by zero in a flat
   or nearly flat history.

4. **Per-observation anomaly score**

   The statistical score displayed in **Per-source anomaly score history** is:

   $$
   A_t=\frac{|y_t-\mu_t|}{\max(\sigma_t,10^{-9})}
   $$

   Components contributing to this score are therefore:

   - the current adjacent change $y_t$;
   - the rolling mean of the preceding $W$ changes;
   - the rolling population standard deviation of those preceding changes;
   - the minimum scale floor $10^{-9}$.

   A larger $A_t$ means the current change is farther from its recent historical
   distribution in standard-deviation units. It is not a probability and is not
   directly comparable with scores from ML, vector or RAG detectors.

5. **Calibration threshold and anomaly flag**

   Calibration scores are generated first. With default contamination
   $c=0.02$, the threshold is the 98th percentile of calibration scores:

   $$
   T=Q_{1-c}(A^{calibration})
   $$

   For both calibration and monitoring rows, a flag is created when:

   $$
   F_t=1[A_t>T]
   $$

   The strict comparison means a score exactly equal to the threshold is not
   flagged. The stored per-source score series contains $A_t$; the aggregate
   dashboard count uses $F_t$.

6. **Anomaly-rate component used by source quality**

   Let $N_s$ be the number of non-missing anomaly scores for source $s$ and
   $F_s$ the number of scores above the threshold:

   $$
   r_{anomaly,s}=\frac{F_s}{N_s}
   $$

   Anomaly count, anomaly rate and status are saved with the candidate quality.
   If history is insufficient or screening fails, `anomalies`/`anomaly_rate` are
   unavailable rather than being treated as proof of clean data.

### Source quality-score formula

The current quality heuristic applies a weighted penalty before converting it to
a score:

$$
Q = 100\max\bigl(0,1-(w_{missing}r_{missing}+w_{stale}r_{stale}+w_{anomaly}r_{anomaly})\bigr)
$$

The quality inputs are:

- `w_missing`, `w_stale`, `w_anomaly`: asset-class weightings for the penalties;
- `r_missing`, `r_stale`, `r_anomaly`: the missing, stale-return and anomaly rates.

Asset-class weights are configured in `config/base.yaml` and must sum to 1. The
quality score is an ordering heuristic, not a measure of vendor truth. Missing
anomaly-rate evidence contributes no anomaly penalty in the current calculation;
it must not be interpreted as proof that the source is anomaly-free.

## Gap-filling prerequisites

Gap methods are registered in `llm_config/construction_actions.yaml`, but
registration alone does not make every method immediately usable. The workflow
validates causal, look-ahead and proxy prerequisites before producing a candidate.

### Causal methods

`forward_fill`, `rolling_median`, and `kalman` use only information available at
or before the missing timestamp. They are suitable for live or point-in-time
construction, subject to the limitations of each method. They do not require
future observations or an external proxy.

### Retrospective methods and look-ahead prerequisites

`linear`, `time`, and `random_forest` may use observations from after a missing
interval. They require the reviewer to explicitly enable **Allow look-ahead
(retrospective use only)** before the candidate can be built.

Prerequisites and controls:

- The run is being used for historical or retrospective analysis.
- The reviewer has explicitly permitted future-observation use for this proposal.
- The analyst understands that using future values can bias point-in-time
  backtests and validation.
- The proposed method leaves no unresolved missing observations.
- Observed source values remain unchanged; only missing observations are filled.

Without explicit permission, the service rejects the method. It does not silently
replace it with a causal alternative. Retrospective methods should not be used
for live construction or any workflow that must reproduce information available
at the original timestamp.

### Proxy methods and prerequisites

`proxy_direct` and `proxy_scaled` require a proxy series to be explicitly attached
before reconstruction.

General proxy prerequisites:

- A proxy CSV is uploaded or a persisted source is selected as proxy.
- Target and proxy timestamps are correctly aligned.
- The proxy contains values at the required missing timestamps.
- Units, currency, price conventions and instrument scope are understood.
- The relationship is reviewed for relevance and possible regime or basis drift.
- Corporate actions, stale quotes, liquidity differences and event effects are
  considered independently of the proxy algorithm.

Method-specific controls:

- **`proxy_direct`** substitutes proxy levels directly. It is appropriate only
  when the proxy represents substantially the same instrument in the same units.
  It is not a substitute for an unrelated index or benchmark.
- **`proxy_scaled`** uses prior target/proxy evidence as a rebasing anchor and
  applies proxy-relative movements. It requires a defensible historical
  relationship, but the reviewer must not assume the relationship remains stable
  through the gap.

If a proxy is missing, unaligned, or has no coverage for a required timestamp,
candidate construction fails rather than silently using another method.

### Review and override behavior

For LLM workflows, repeated gap-advice requests can be pinned to the persisted
playbook method so identical persisted inputs do not produce changing model
recommendations. The LLM explains that method and its risks; it cannot commit the
repair. The reviewer may still override the suggested method in the dashboard,
subject to the same prerequisite validation and both human approval gates.

Final-review constraints:

- compare missing-before and missing-after counts;
- confirm that observed values changed is zero;
- review return volatility and maximum absolute return before and after;
- inspect the selected source lineage and method rationale;
- reject the proposal to return to gap selection if prerequisites or results are
  unsuitable.

### Construction database relationships

```mermaid
erDiagram
    construction_analysts o|--o{ construction_run_context : starts
    construction_runs ||--|| construction_run_context : identifies
    construction_runs o|--o{ construction_run_context : precedes
    construction_runs ||--o{ construction_candidates : screens
    construction_runs ||--o{ construction_lineage : selects
    construction_runs ||--o{ construction_events : audits
    construction_runs ||--o{ construction_reasoning : recommends
    construction_runs ||--o{ construction_traces : records
    series_values ||--o{ construction_candidates : supplies
```

The `construction_history` view computes the current revision. Deleting a selected run
removes its candidate and approved observations, lineage, decisions, operation records
and traces in one database transaction. Later revisions are reconnected to the previous
surviving run. Other assets and revisions keep their observations.

During a recommendation, the UI shows provider calls and tool actions as they complete.
Open **Agent decisions** to inspect the model's stated rationale, actual model ID, tool
sequence, usage, provider-labelled reasoning summary and reasoning-token count when supplied. **Export run for training (JSONL)**
includes numerical quality evidence, model decisions, session traces and recorded human
review events. A reasoning-token count measures usage; the explanation field contains the
rationale returned as part of the model's answer.

The construction CLI and dashboard share `LLMContext`. A context restores the previous
session on exit, including when a provider raises an exception.

## LLM and embedding interaction design

StratFlow separates chat/model operations from embedding operations through
operation-scoped contexts:

- `LLMContext` owns provider/model selection, the lazy chat client, chat model
  catalogue, credentials, session ID and LLM traces.
- `EmbeddingContext` owns provider/model selection, the lazy embedding client,
  embedding model catalogue, credentials and batch settings.
- `AIContext` exposes both contexts as `ai.llm` and `ai.embedding` and is the
  preferred operation boundary for workflows that use either or both.

```mermaid
flowchart LR
    UI[Dashboard / CLI / Notebook] --> AI[AIContext]
    AI --> LLM[LLMContext]
    AI --> EMB[EmbeddingContext]
    LLM --> CHAT[Lazy chat client]
    EMB --> VECTOR[Lazy embedding client]
    CHAT --> CHATALOG[Chat model catalogue]
    VECTOR --> EMCATALOG[Embedding model catalogue]
    CHATALOG --> CACHE[Persistent model cache]
    EMCATALOG --> CACHE
```

Contexts are lazy and reused within one operation. `client`/`chat` and
`embeddings` properties create providers only when first used. Child contexts
carry the same operation/model settings for worker threads or LangGraph nodes.
Standalone factory calls remain compatibility fallbacks, but application workflows
and dashboard tabs should pass contexts instead of rebuilding clients.

```python
from stratflow.clients.context import AIContext
from stratflow.clients import LLMRequest
from stratflow.config import load_app_config

with AIContext.from_config(load_app_config(), origin="service") as ai:
    response = ai.llm.chat.request(
        LLMRequest("Summarise the available quality evidence.")
    )
    vectors = ai.embedding.embeddings.embed_documents(
        ["vendor quality", "gap risk"]
    )
```

For chat-only legacy integrations:

```python
from stratflow.clients.context import LLMContext
from stratflow.clients import LLMRequest
from stratflow.config import load_app_config

with LLMContext(load_app_config()) as ctx:
    response = ctx.chat.request(LLMRequest("Summarise the available quality evidence."))
```

### Cache-first model discovery

Provider model lists are activated by `llm.model_catalog` and
`embedding.model_catalog` in `config/base.yaml`. Environment YAML profiles use
the same deep-merge mechanism and can override or extend provider lists.

- Normal UI reruns and CLI operations read the configured/cache model list first.
- A provider is probed only on cache miss or an explicit refresh action.
- AI Control provides separate chat and embedding refresh buttons.
- CLI supports explicit model-list refresh and cache-list output.
- Cache entries are keyed by provider, endpoint, model kind and credential
  fingerprint; API keys and OAuth credentials are never stored in cache values.
- If discovery fails, the context keeps the exact configured/model ID and
  exposes a cache/discovery warning instead of inventing a preferred model.

Provider and model selection remain operation-scoped. Raw market arrays, API
credentials, hidden reasoning and secrets are not stored in model-cache or
context state. Numerical services remain authoritative; model and embedding
outputs are advisory until independently validated and approved.


To publish a version, set the same version in `pyproject.toml` and
`src/stratflow/__init__.py`, commit the changes, and push a matching Git tag
(for example `v0.25.0`). The workflow builds and tests on Linux, Windows and
macOS before publishing the assets with generated release notes. Branch pushes
and pull requests run verification only.

See the [setup instructions](docs/CONDA_SETUP.md). Document Intelligence, Jupyter and
Excel remain integrated in the main application.


StratFlow provides six primary dashboard pages: Time-Series Construction,
Research & Experimentation, Model Evaluation, Anomaly Detection,
**Document Intelligence**, and **Tools**.
Tools includes the previous environment/file diagnostics, a local JupyterLab
start/stop panel (disabled by default for security), and Excel setup guidance.
For details see `docs/PRODUCTION_RESEARCH_TOOLS_EXCEL.md`.

### JupyterLab (local workstation)

```bash
conda activate start_flow
python -m pip install -e ".[notebooks,excel]"
# In config/base.yaml set tools.jupyter_launch_enabled: true, after reviewing security
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open the **Tools** tab to launch/stop a loopback-only JupyterLab server. A
random token protects its URL; do not expose the Streamlit dashboard publicly
when local launching is enabled. JupyterLab can also be run from a terminal.

### Excel desktop integration — Python via xlwings

```bash
conda activate start_flow
python -m pip install -e ".[excel]"
xlwings addin install
stratflow_excel demo
```

See `excel/README.md` for the starter workbook and minimal `RunPython` VBA
module. StratFlow calculation and agent logic is exclusively in Python and
reused across the Excel bridge and dashboard. Desktop Excel on Windows/macOS
is required; the included `.xlsx` requires saving as `.xlsm` and importing the
VBA bridge to activate commands. No licence-restricted proprietary add-in is
bundled.

