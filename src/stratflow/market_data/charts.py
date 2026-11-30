"""Deterministic charts built from numeric tool results, never executed LLM code."""

import re

import pandas as pd

from .base import MarketChart, MarketDataQuery, MarketDataResult


def chart_style(prompt: str, requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if re.search(r"\bpie\s*(chart|plot)?\b", prompt, re.I):
        return "pie"
    if re.search(r"\b(line|plot|graph|chart|draw|visuali[sz]e)\b", prompt, re.I):
        return "line"
    return "none"


def build_market_chart(result: MarketDataResult, query: MarketDataQuery,
                       prompt: str = "") -> MarketChart | None:
    kind = chart_style(prompt, query.chart)
    if kind == "none":
        return None
    if kind == "line":
        if result.action != "historical":
            raise ValueError("Line charts require a historical price query")
        frame = result.frame.dropna(subset=["close"]).sort_values("timestamp")
        if frame.empty:
            return None
        return MarketChart("line", "Historical closing prices", frame,
                           caption="Recorded daily/weekly/monthly closes; prices may use different units or currencies.")
    if kind == "pie":
        if result.action != "fundamentals":
            raise ValueError("Pie charts use fundamentals; choose Fundamentals and market cap or revenue")
        if query.metric == "sector_counts":
            if "sector" not in result.frame:
                raise ValueError("Fundamental data contains no sectors")
            frame = (result.frame.dropna(subset=["sector"]).groupby("sector")
                     .size().rename("value").reset_index().rename(columns={"sector": "ticker"}))
            caption = "Share of selected instruments by sector count; not portfolio weights."
            title = "Sector distribution (instrument count)"
        else:
            if query.metric not in {"market_cap", "total_revenue"}:
                raise ValueError("Pie chart metric must be market_cap, total_revenue or sector_counts")
            if query.metric not in result.frame:
                raise ValueError(f"Fundamental data contains no {query.metric} values")
            frame = result.frame[["ticker", query.metric]].copy()
            frame["value"] = pd.to_numeric(frame[query.metric], errors="coerce")
            frame = frame[["ticker", "value"]].dropna()
            caption = ("Proportion of the selected companies' " + query.metric.replace("_", " ")
                       + "; not portfolio weights or returns.")
            title = "Selected-company " + query.metric.replace("_", " ")
        frame = frame[frame["value"] > 0]
        if len(frame) < 2:
            raise ValueError("Pie chart requires at least two positive-valued groups")
        return MarketChart("pie", title, frame, x="ticker", y="value", caption=caption)
    raise ValueError(f"Unknown chart style: {kind}")
