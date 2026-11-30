"""Read multiple CSV market series into one aligned, auditable DataFrame.

This module is independent of Streamlit and LLMs for CLI, tests and batch use.
Supports one date/value column pair, long ticker/date/value, and wide date/OHLCV
or date/multiple-asset CSVs. Never invents values or forward-fills joins.
"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from collections.abc import Iterable

import pandas as pd


@dataclass(frozen=True)
class SeriesCollection:
    frame: pd.DataFrame
    source_files: tuple[str, ...]

    @property
    def assets(self) -> tuple[str, ...]:
        return tuple(self.frame.columns)


def read_time_series_files(files: Iterable[tuple[str, bytes]], *,
                           date_column: str = "date", value_column: str = "value",
                           join: str = "outer", max_files: int = 30,
                           max_file_bytes: int = 20_000_000) -> SeriesCollection:
    if join not in {"inner", "outer"}:
        raise ValueError("Series calendar join must be outer or inner")
    items = list(files)
    if not items or len(items) > max_files:
        raise ValueError(f"Supply 1 to {max_files} CSV files")
    outputs: list[pd.DataFrame] = []
    names: set[str] = set()
    for filename, content in items:
        if not filename.lower().endswith(".csv"):
            raise ValueError(f"Only CSV time series supported: {filename}")
        if len(content) > max_file_bytes:
            raise ValueError(f"File exceeds {max_file_bytes} bytes: {filename}")
        raw = pd.read_csv(BytesIO(content))
        if date_column not in raw.columns:
            raise ValueError(f"{filename}: missing date column {date_column}")
        if len(raw) > 1_000_000:
            raise ValueError(f"{filename}: too many observations")
        idx = pd.to_datetime(raw[date_column], errors="raise", utc=True).dt.tz_convert(None)
        asset = Path(filename).stem
        if "ticker" in raw.columns and value_column in raw.columns:
            piv = raw.assign(**{date_column: idx}).pivot(index=date_column,
                                                       columns="ticker", values=value_column)
            piv.columns = [str(x) for x in piv.columns]
        elif value_column in raw.columns:
            piv = pd.DataFrame({asset: raw[value_column].to_numpy()}, index=pd.DatetimeIndex(idx))
        else:
            columns = [col for col in raw.columns if col != date_column]
            if not columns:
                raise ValueError(f"{filename}: no numerical columns to construct")
            if len(columns) == 1:
                columns = [columns[0]]
                label = [asset]
            else:
                label = [f"{asset}.{col}" for col in columns]
            piv = pd.DataFrame(raw[columns].to_numpy(), index=pd.DatetimeIndex(idx), columns=label)
        piv.index.name = "date"
        if piv.index.has_duplicates:
            raise ValueError(f"{filename}: duplicate timestamps (resolve before construction)")
        if any(col in names for col in piv.columns):
            raise ValueError(f"Repeated asset names in source CSVs: {filename}")
        for col in piv.columns:
            names.add(str(col))
        numeric = piv.apply(pd.to_numeric, errors="coerce").astype(float)
        invalid_tokens = piv.notna() & numeric.isna()
        if invalid_tokens.any().any():
            raise ValueError(f"{filename}: non-numeric observations; correct source errors first")
        if not numeric.replace([float("inf"), -float("inf")], float("nan")).equals(numeric):
            raise ValueError(f"{filename}: infinite observations are invalid")
        if numeric.notna().sum().sum() == 0:
            raise ValueError(f"{filename}: no valid numeric observations")
        outputs.append(numeric.sort_index())
    combined = pd.concat(outputs, axis=1, join=join).sort_index()
    if combined.empty:
        raise ValueError("No common dates available for selected join")
    return SeriesCollection(combined, tuple(name for name, _ in items))
