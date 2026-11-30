# Financial anomaly, gap repair and embedding methodology validation

This document describes how to assess the methods in `stratflow` before
relying on their outputs, how to detect changes in their operating environment,
and which evidence should be retained for ongoing review. It applies to FX
spot and implied volatility, equity prices and implied volatility, and bond
prices. All quoted operating thresholds in the sample configuration are
**research defaults**, not production approvals.

## 1. Intended uses and decision boundaries

The library identifies unusual movements in financial observations, offers
alternative ways to reconstruct missing ticks, and stores analysis and audit
history. It does not autonomously declare market data erroneous or approve
imputed quotes for trading, risk valuation or regulatory reporting.

The pipeline uses three chronological partitions: training/reference,
calibration, and monitoring. Fitting, preprocessing and hyperparameter
selection must respect time order. An alert requires an independent evidence
path, such as a second quote source, a market-data incident record or a human
review. Imputation should retain the original missing-value mask and the
provenance of every repaired observation.

## 2. Methodologies, assumptions and limitations

| Method | Assumptions | Primary limitations | Minimum useful validation |
| --- | --- | --- | --- |
| Rolling z-score | Local return mean/variance is informative; history window representative | Regime shifts, heavy tails, nonstationarity, overlapping points | Walk-forward thresholds, synthetic jumps, false-alert rate by regime |
| Vector kNN distance | Similar normalized historical windows imply common behaviour | Dimensionality, redundant windows, changing history, distance concentration | Chronological backtest, perturbation tests, nearest-pattern inspection, drift and index consistency |
| Isolation Forest | Unusual partitions isolate anomalies; training history representative | Sensitivity to contamination, feature scaling, pooled regimes | Seeded anomalies, feature stability, sensitivity/precision study |
| Local Outlier Factor | Local feature density reflects normal patterns | Sparse regimes, neighbourhood choice, novelty behavior | Holdout event recall, false positives, k-sensitivity |
| Forward fill | Latest valid tick remains informative for a short time | Flat periods, suppressed volatility; no leading value | Artificial-gap MAE, lag sensitivity, quote staleness |
| Rolling median | Recent typical observations approximate missing ones | Loses jumps and drift; window choice | Spike robustness, burst-gap and regime-transition tests |
| Kalman filter | Approximately random-walk latent process plus measurement noise | Misspecified variances or nonlinear dynamics | Innovation residuals, gap length sensitivity, parameter stress |
| Linear interpolation | Smooth path between known endpoints | Uses future values; smooths high volatility | Historical-only errors and explicit lookahead control |
| Time interpolation | Timestamp durations reflect progression | Future endpoint, session/holiday dynamics | Irregular-calendar tests and reference-source comparison |
| Random forest imputer | Training patterns are transferable to missing rows | Leakage, structural shifts, uncertain extrapolation | Out-of-time masks, stable feature pipeline, feature relevance |
| LiteLLM text embeddings | Text model captures semantic analogies in serialized windows | Not financial scale-aware; token, model and representation drift | Compare against numeric windows under same splits/labels, latency and cost |

For return-series detectors, avoid training directly on raw nonstationary
levels without a justified transformation. Document sampling frequency,
currency, quote conventions, volatility units, contract conventions, calendar,
timezone, and source data revisions.

## 3. Understanding the three-dimensional embedding plot

The dashboard and notebook `12_embedding_anomaly_3d.ipynb` show historical
vectors, monitoring windows and anomaly flags in an interactive three-dimensional
plot. The underlying process is:

1. Convert the reference financial series into rolling windows and fit the
   numeric scaler *only* on historical reference values. If the experimental
   LiteLLM encoder is enabled, it translates each normalized window into text
   and obtains model embeddings through `EmbeddingClient`.
2. Find nearest reference vectors using Euclidean distance in the **original
   full-dimensional space**; mean k-nearest distance is the anomaly score.
3. Fit PCA with three components to *reference vectors only*. Transform
   monitoring vectors using the unchanged PCA model.
4. Display normal/flagged monitoring windows and lines joining a selected
   window to its real nearest historical neighbours. Report variance retained
   by PCA so the limitations of the flattened view remain visible.

The three-dimensional spacing may disagree with high-dimensional ranking when
variance is lost. **Do not calculate or recalibrate anomaly scores from the
display coordinates.** The plot explains a detector decision; it is not an
independent anomaly model.

## 4. Validation design and controlled experiments

### Historical and simulated data

- Use labelled quote defects where available: stale ticks, crossed quotes,
  erroneous digits, abnormal interpolation, incorrect units, bad fixes.
- Supplement scarce real labels with reproducible synthetic anomalies that
  explicitly mark insertion date, magnitude and anomaly type.
- Introduce missing intervals of varied durations and locations; evaluate
  reconstruction only at positions with known simulated truth.
- Preserve the unmodified series and compare each imputer's MAE, RMSE,
  coverage and bias. Do not infer real-world accuracy solely from synthetic
  reconstruction.
- Evaluate separately for FX spot, FX volatility, equities, equity volatility
  and bonds, as regimes and signal distributions differ.

### Temporal splitting and leakage controls

Test windows must occur after their training and calibration intervals.
Feature scaling, embedding projection, model-fitting and threshold selection
must use only data available at the decision time. Retrospective fillers
(`linear`, `time`, `random_forest`) must be **excluded** from live backtests or
handled in an explicitly labelled historical reconciliation experiment.

For event detection, evaluate alerts within a defined time tolerance rather
than counting every overlapping flagged window as an independent defect.
Record time to detection, event-level precision and recall, and analyst time
per investigation. Prefer walk-forward tests over random train/test splits.

## 5. Ongoing monitoring controls

| Control | Example statistic | Interpretation | Suggested response |
| --- | --- | --- | --- |
| Completeness | Missing-rate change, stale age, duplicates, late ticks | Upstream source/ingestion problem | Reconcile provider, quarantine records if necessary |
| Distribution drift | PSI based on fixed reference quantile bins | Shape shift; not direct error probability | Inspect regime, update risk assessment and labels |
| KS diagnostic | KS statistic and descriptive p-value | Marginal distribution change | Use block/bootstrap methods for dependent series |
| Scale drift | Rolling return variance, residual distribution | Change in observed volatility | Reassess window and model calibration |
| Embedding drift | Centroid shift / reference spread | Movement of representation space | Check model version, encoder inputs and neighbour stability |
| Alert drift | Alerts per 1,000 ticks; episode duration | More/fewer flagged events than expected | Check for real volatility, noisy source and threshold errors |
| Labelled accuracy | Event precision, recall, F1, false-positive rate | Direct operational usefulness where labels exist | Investigate failure modes and retraining/rollback criteria |
| Gap repair | Artificial-mask MAE/RMSE, fill rate, adjustment count | Imputation quality under controlled conditions | Recalibrate or change method; flag uncertain fills |
| Operational health | Embedding/LLM request latency, failure rate, queue size | Service impact; may not alter detector accuracy | Circuit breakers, fallback, provider availability |

The `monitoring.DriftMonitor` computes PSI, KS diagnostics, mean/std changes,
missingness, optional alert metrics and optional normalized embedding centroid
shift. Supply independent reviewed labels to obtain precision, recall, F1 and
false-positive rate. Without labels, these accuracy metrics **cannot** be
inferred from drift, score quantiles or anomaly frequency.

PSI bins are based on reference quantiles, not recomputed from the monitored
sample. The sample `config/base.yaml` uses `psi_warning: 0.2` and `ks_alpha: 0.01`
for research alerts. These cutoffs require **empirical validation per market
and sampling scheme**. KS p-values are not calibrated under autocorrelation,
and repeated checks create multiple-testing concerns. Where decisions depend
on significance, use stationary/block resampling, regime-aware baselines and
appropriate multiplicity controls.

## 6. Concept drift is different from input drift

Input drift means the distribution of observed market factors has moved.
Concept drift means the relationship between a feature vector and a *confirmed
bad quote or event* has changed. The former can be detected without labels;
the latter requires labels, proxies independently validated against labels,
or a carefully defined feedback process. A legitimate high-volatility regime
can increase anomaly alerts without lowering detector quality, and stable PSI
does not guarantee precision has remained high.

## 7. Monitoring cadence and escalation

- **Each ingestion batch:** enforce schema/timestamp/duplicates/nonfinite
  checks, completeness and vendor reconciliation where available.
- **Daily (or each monitoring run):** record distributions, alert volume,
  anomalous episode counts, unresolved gaps and service failures; compare
  against instrument-specific trailing baselines.
- **Weekly or per material incident:** review alert samples and known false
  negatives with researchers or market-data specialists; stratify by product,
  calendar, source and regime.
- **Monthly or upon structural change:** run walk-forward tests, update
  precision/recall and gap reconstruction studies; investigate PCA/embedding
  drift and changes in nearest-neighbour composition.
- **Before model/model-provider changes:** rerun frozen labelled benchmarks,
  benchmark latency, record changes to embedding dimensionality and model IDs,
  get approval before replacing the current reference or thresholds.

Record each monitoring report and critical decision with a UTC timestamp,
configuration version, model identifier, feature/preprocessing version,
instrument, data snapshot hash, baseline period, current period, metric values,
evidence link and reviewer. SQLite's operation log demonstrates this shape;
production governance requires role-based permissions and immutable audit
retention.

## 8. Automated documentation generation

The notebooks are the **single source of truth** for explanatory narrative,
code examples, simulations, validation tables and plots. The generator
`scripts/build_methodology_report.py` reads selected notebooks, optionally
executes their cells and embeds newly generated PNG figures directly into Word
and PDF. No separate chart image files or manually maintained report paragraphs
are needed. A `report_manifest.json` records each notebook's SHA-256 checksum,
generation timestamp, and which figures were embedded.

```bash
conda activate start_flow
python -m pip install -e '.[dev,notebooks,reporting]'

# All 16 methodology notebooks; refresh every notebook figure.
python scripts/build_methodology_report.py --format both --execute

# Only the new validation studies (useful for fast iteration).
python scripts/build_methodology_report.py --pattern '1[23]*.ipynb' --format both

# Offline text/code document without re-executing kernels; no new figures.
python scripts/build_methodology_report.py --skip-execution --format pdf
```

Generated files are `~/stratflow/reports/financial_methodologies.docx`,
`~/stratflow/reports/financial_methodologies.pdf` and `~/stratflow/reports/report_manifest.json`.
Notebook execution is the default. For Plotly's interactive 3D figure, the
3D notebook also creates a Matplotlib static counterpart that embeds cleanly
in printed reports; use the dashboard's HTML export for full interactivity.
For reproducibility, pin dependencies, seed simulations, and record the model
and data versions for every evaluation.
