"""Generate the fully reproducible proxy-RAG equity/index methodology notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cells = [
        nbf.v4.new_markdown_cell("""# 16 — Proxy-aware RAG: stock versus index basket

**Objective.** Determine whether an equity price jump is *unexpected relative to
its market and sector proxies*, rather than merely unusual in isolation.

We simulate three correlated indexes (SP500, TECH, SECTOR), an equity with a
stable proxy beta, two **legitimate broad market moves** and six known equity-only
quote spikes/reversals. All series are illustrative, not real vendor data.

**Method:** calculate log returns; weight index returns into one basket; fit
`stock_return = alpha + beta * basket_return + residual` **only on the training
period**. Retrieve nearest historical *residual windows* using numeric RAG;
calibrate novelty z scores on a later period; flag only in the monitoring period.
Optional LiteLLM may explain evidence but cannot change numerical decisions."""),
        nbf.v4.new_code_cell("""import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from dataclasses import replace
from stratflow.anomaly_rag.proxies import generate_equity_proxy_case, ProxyAnomalyRAGProcessor
from stratflow.anomaly_rag.instructions import load_instruction_library, format_instruction_block
from stratflow.config import load_app_config

sns.set_theme(style="whitegrid")
scenario = generate_equity_proxy_case(n=800, seed=2026)
levels = pd.concat([scenario.target.rename("EQUITY"), scenario.proxies], axis=1)
print("Benchmark labels:", list(scenario.proxies.columns))
print("Injected stock-only bad ticks:", scenario.injected_timestamps)
print("Legitimate market-wide shocks:", scenario.market_shock_timestamps)
display(levels.head())"""),
        nbf.v4.new_markdown_cell("""## 1. Compare the price paths

Index and stock price units differ, so **rebasing to 100** allows visual comparison.
Rebasing is for plots, not used to estimate returns. Compare the full history;
market-wide shocks move the stock and its proxies together while stock-only
bad ticks affect the equity separately."""),
        nbf.v4.new_code_cell("""rebased = levels.div(levels.iloc[0]).mul(100)
fig, ax = plt.subplots(figsize=(13, 4.5))
for column in rebased:
    sns.lineplot(x=rebased.index, y=rebased[column], label=column, ax=ax)
ax.set(ylabel="Rebased price", title="Simulated equity and market/sector indexes")
plt.show()"""),
        nbf.v4.new_markdown_cell("""## 2. Parameterised proxy instruction

The structured prompt controls window size, metric type, similarity count,
calibration threshold and **proxy_mode / proxy_weights**. Parameter values
are validated; narrative instructions are *not executable code*. For one
benchmark choose `proxy_mode: single` and `SP500=1.0`. For a basket choose
`proxy_mode: basket` with two or more named positive weights. Weights are
normalised to sum to 1."""),
        nbf.v4.new_code_cell("""templates = load_instruction_library()
single = templates["equity_proxy_index"].parameters
basket = templates["equity_proxy_basket"].parameters
print(format_instruction_block(basket))
print("Available proxy templates:", [k for k, v in templates.items()
                                      if v.parameters.proxy_mode != "none"])"""),
        nbf.v4.new_markdown_cell("""## 3. Historical residual retrieval

Estimate intercept and beta using the first 60% of **return** observations only;
calibrate the reference-normalised nearest-neighbour retrieval scores on the
next 20%; evaluate on the final 20%. Historical training windows never contain
future monitoring observations.

RAG scores novel *residual* patterns; its output is statistical evidence, not
a verified data-quality defect. Large movements already explained by the
indexes should not automatically be flagged."""),
        nbf.v4.new_code_cell("""cfg = load_app_config(profile="dev")
processor = ProxyAnomalyRAGProcessor(cfg)
report_basket = processor.run(scenario.target, scenario.proxies, basket,
                             template="equity_proxy_basket",
                             known_labels=list(scenario.injected_timestamps))
report_index = processor.run(scenario.target, scenario.proxies[["SP500"]], single,
                            template="equity_proxy_index",
                            known_labels=list(scenario.injected_timestamps))
print("Basket beta and weights:", report_basket.summary["proxy_beta"],
      report_basket.summary["proxy_weights"])
print("Training R²:", report_basket.validation["proxy_training_r_squared"])
display(report_basket.scores.head())"""),
        nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
data = report_basket.scores
sns.lineplot(x=data.index, y=data["target_return"], ax=axes[0],
             label="Observed stock return")
sns.lineplot(x=data.index, y=data["expected_return"], ax=axes[0],
             label="Expected basket-driven return")
axes[0].set_ylabel("Log return")
sns.lineplot(x=data.index, y=data["z_score"], ax=axes[1], color="teal")
axes[1].axhline(basket.z_score_threshold, color="crimson", linestyle="--")
flagged = data[data.is_anomaly]
axes[1].scatter(flagged.index, flagged.z_score, color="crimson", s=20)
axes[1].set_ylabel("Calibrated RAG novelty z")
axes[0].set_title("Observed equity returns vs beta-adjusted proxy basket")
plt.show()"""),
        nbf.v4.new_markdown_cell("""## 4. Validation: stock-only errors versus market moves

Injecting known errors is useful for unit testing. Precision/recall/F1 must be
interpreted carefully because RAG windows overlap; alerts can persist beyond
the injected timestamp. Check **episode detection** and independent market
data rather than treating every overlapping window as a distinct quote issue."""),
        nbf.v4.new_code_cell("""known = report_basket.scores.index.intersection(scenario.injected_timestamps)
market = report_basket.scores.index.intersection(scenario.market_shock_timestamps)
diagnostics = pd.DataFrame({
    "case": ["Equity-only bad ticks", "Market-wide shocks"],
    "known_events": [len(known), len(market)],
    "flagged_events": [int(report_basket.scores.loc[known, "is_anomaly"].sum()),
                       int(report_basket.scores.loc[market, "is_anomaly"].sum())],
})
display(diagnostics)
display(pd.DataFrame([{
    "method": name, "training_R2": report.validation["proxy_training_r_squared"],
    "flagged_windows": report.summary["anomalies"],
    "alert_episodes": report.summary["n_events"],
} for name, report in [("SP500 only", report_index),
                       ("weighted basket", report_basket)]]))
display(pd.Series(report_basket.validation))"""),
        nbf.v4.new_markdown_cell("""## 5. Assumptions, limitations and production controls

- **Causality:** beta and embedding normalisation are fitted exclusively on
  the training partition; calibration is subsequent, monitoring is later.
- **Sampling:** target and proxy timestamps must match exactly. The engine
  rejects missing, duplicate, unsynchronised or nonpositive price levels.
- **Model risk:** a one-factor weighted benchmark assumes a reasonably stable
  relationship; beta changes, factor drift, corporate actions and dividends
  require independent controls and possibly refitting under governance.
- **Data drift:** monitor residual PSI/KS, reference versus monitoring embedding
  centroid, calibration alert rate, index-stock rolling correlation and proxy
  tracking error; investigate before automatically recalibrating.
- **Validation:** use synthetic labelled bad ticks, held-out instrument data,
  event grouping, false positive rates during real market shocks, rolling
  backtests, independent quote sources and approval before remediation.
- **LLM:** textual explanations are optional and never affect numeric flags.

Export refreshed data from `report_basket.to_json()` and
`report_basket.to_markdown()` or generate consolidated Word/PDF documentation
with the existing `scripts/build_methodology_report.py`."""),
    ]
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    })
    destination = ROOT / "notebooks" / "16_equity_proxy_rag.ipynb"
    destination.write_text(nbf.writes(notebook), encoding="utf-8")
    print(f"Generated {destination}")


if __name__ == "__main__":
    main()
