"""Regenerate deterministic target/index CSVs for CLI and independent analysis.

Run: python scripts/generate_proxy_sample_data.py
"""

from pathlib import Path

from stratflow.anomaly_rag.proxies import generate_equity_proxy_case


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "examples"
    root.mkdir(exist_ok=True)
    demo = generate_equity_proxy_case()
    datasets = {"equity_target": demo.target, **demo.proxies.to_dict("series")}
    for name, series in datasets.items():
        series.rename("value").to_frame().to_csv(root / f"{name}.csv", index_label="date")
    labels = demo.target.index.to_series().isin(demo.injected_timestamps)
    market = demo.target.index.to_series().isin(demo.market_shock_timestamps)
    import pandas as pd

    pd.DataFrame({"date": demo.target.index, "equity_only_bad_tick": labels.values,
                  "common_market_move": market.values}).to_csv(root / "validation_labels.csv",
                                                                 index=False)
    print(f"Wrote seeded equity target, 3 proxies and validation labels to {root}")


if __name__ == "__main__":
    main()
