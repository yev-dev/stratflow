"""Render market charts in Streamlit or export as PNG from CLI."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from stratflow.market_data.base import MarketChart


def market_figure(chart: MarketChart):
    fig, ax = plt.subplots(figsize=(9, 4.7))
    if chart.kind == "line":
        sns.lineplot(data=chart.frame, x=chart.x, y=chart.y, hue=chart.group,
                     ax=ax, errorbar=None)
        ax.set_xlabel("Date")
        ax.set_ylabel("Close (instrument currency)")
        fig.autofmt_xdate()
    elif chart.kind == "pie":
        labels = chart.frame[chart.x].astype(str)
        values = chart.frame[chart.y].astype(float)
        ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90,
               textprops={"fontsize": 10})
        ax.axis("equal")
    else:
        plt.close(fig)
        raise ValueError("Unknown chart type")
    ax.set_title(chart.title)
    fig.tight_layout()
    return fig


def save_market_chart(chart: MarketChart, destination: str | Path) -> Path:
    path = Path(destination).expanduser().resolve()
    if path.suffix.lower() != ".png":
        raise ValueError("Chart output must be a .png file")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = market_figure(chart)
    try:
        figure.savefig(path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(figure)
    return path
