"""
Generate human-readable symbols for clustered dolphin segments.

Symbols combine rounded mean frequency with an arrow indicating overall slope.
Collisions are resolved by appending the feature cluster id.
"""

from __future__ import annotations

import pandas as pd


def _shape_symbol(mean_khz: float, delta_khz: float) -> str:
    rounded = f"{mean_khz:.2f}"
    arrow = "▲" if delta_khz >= 0 else "▼"
    return f"{rounded}{arrow}"


def assign_symbols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'symbol' column derived from mean frequency and delta.

    If duplicates occur within different clusters, append '_c{id}' so each
    cluster retains a distinct symbol.
    """
    df = df.copy()
    df["symbol_base"] = [
        _shape_symbol(mean, delta) for mean, delta in zip(df["mean_kHz"], df["delta_kHz"])
    ]
    # detect collisions across feature clusters
    duplicates = (
        df.groupby(["symbol_base", "feature_cluster"])
        .size()
        .reset_index()
    )
    # map to final symbol
    symbols = []
    seen = {}
    for _, row in df.iterrows():
        base = row["symbol_base"]
        cluster = row["feature_cluster"]
        key = (base, cluster)
        if key in seen:
            symbols.append(seen[key])
            continue
        # if base occurs in multiple clusters, append suffix
        if (duplicates["symbol_base"] == base).sum() > 1:
            final = f"{base}_c{cluster}"
        else:
            final = base
        seen[key] = final
        symbols.append(final)
    df["symbol"] = symbols
    df.drop(columns=["symbol_base"], inplace=True)
    return df


__all__ = ["assign_symbols"]
