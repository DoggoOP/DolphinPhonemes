"""
Helpers for loading Wolfram-exported segment metadata into pandas.

The current CSV format stores one pseudo-JSON object per line, e.g.
{clip_id : 2021..., segment_id : 1, ...}. We parse these rows into a DataFrame,
coerce numeric types, and expose a basic sanity-check function so downstream
clustering code starts with clean data.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

NUMERIC_COLUMNS = {
    "t0",
    "t1",
    "duration_s",
    "slope",
    "mean_kHz",
    "range_kHz",
    "delta_kHz",
    "mad_kHz",
}
INT_COLUMNS = {"segment_id"}
STRING_COLUMNS = {"clip_id", "label"}


def _split_keyvals(row: str) -> List[str]:
    """Split the pseudo-JSON row into key/value strings."""
    cleaned = row.strip().strip('"').strip()
    if cleaned.startswith("{") and cleaned.endswith("}"):
        cleaned = cleaned[1:-1]
    # Keys never contain commas, so a simple split suffices.
    return [part.strip() for part in cleaned.split(",") if part.strip()]


def _parse_value(key: str, value: str):
    """Convert raw string values into ints/floats/strings."""
    value = value.strip()
    if key in STRING_COLUMNS:
        return value
    if key in INT_COLUMNS:
        return int(float(value))
    try:
        return float(value)
    except ValueError:
        return value


def _parse_row(line: str) -> Optional[Dict[str, object]]:
    if not line.strip():
        return None
    keyvals = _split_keyvals(line)
    data: Dict[str, object] = {}
    for kv in keyvals:
        if " : " not in kv:
            continue
        key, value = kv.split(" : ", 1)
        key = key.strip()
        data[key] = _parse_value(key, value)
    return data


def load_segments(path: Path | str = Path("data/segments.csv")) -> pd.DataFrame:
    """Load the Wolfram-exported segments CSV into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    rows: List[Dict[str, object]] = []
    with path.open() as fh:
        for line in fh:
            parsed = _parse_row(line)
            if parsed:
                rows.append(parsed)
    if not rows:
        raise ValueError(f"No segment rows parsed from {path}")
    df = pd.DataFrame(rows)
    expected_cols = ["clip_id", "segment_id", "t0", "t1", "duration_s", "slope", "mean_kHz", "range_kHz", "delta_kHz", "mad_kHz"]
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return df


def sanity_checks(df: pd.DataFrame) -> None:
    """Raise if obvious data issues are detected."""
    if df.isna().any().any():
        raise ValueError("NaNs detected in segment data.")
    if (df["duration_s"] <= 0).any():
        raise ValueError("Non-positive segment durations found.")
    if (df["mean_kHz"] < 0).any():
        raise ValueError("Negative mean_kHz values detected.")


__all__ = ["load_segments", "sanity_checks"]
