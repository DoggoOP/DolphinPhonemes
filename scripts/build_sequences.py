#!/usr/bin/env python3
"""
Construct per-clip symbol sequences and basic motif stats.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import List

import pandas as pd

from src.sequences.symbolizer import assign_symbols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build symbol sequences from clustered segments.")
    parser.add_argument("--input", type=Path, default=Path("data/interim/segment_clusters.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/sequences.jsonl"))
    parser.add_argument("--motifs", type=Path, default=Path("data/interim/sequence_counts.csv"))
    parser.add_argument("--ngram-min", type=int, default=2)
    parser.add_argument("--ngram-max", type=int, default=5)
    parser.add_argument("--min-length", type=int, default=1, help="minimum symbols per clip to keep")
    parser.add_argument("--min-unique", type=int, default=1, help="minimum distinct symbols per clip")
    return parser.parse_args()


def ngrams(tokens: List[str], n: int):
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i : i + n])


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    if "feature_cluster" not in df.columns:
        raise SystemExit("Input CSV must include 'feature_cluster' labels. Run run_clustering.py first.")
    df = assign_symbols(df)

    df.sort_values(["clip_id", "segment_id"], inplace=True)
    clip_groups = df.groupby("clip_id")
    num_sequences = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ngram_counter: Counter = Counter()

    with args.output.open("w") as fh:
        for clip_id, group in clip_groups:
            symbols = group["symbol"].tolist()
            clusters = group["feature_cluster"].tolist()
            if len(symbols) < args.min_length or len(set(symbols)) < args.min_unique:
                continue
            num_sequences += 1
            record = {
                "clip_id": clip_id,
                "symbols": symbols,
                "feature_clusters": clusters,
            }
            fh.write(json.dumps(record) + "\n")
            for n in range(args.ngram_min, args.ngram_max + 1):
                ngram_counter.update(ngrams(symbols, n))

    args.motifs.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"ngram": ",".join(tokens), "count": count, "length": len(tokens)}
        for tokens, count in ngram_counter.items()
    ]
    if rows:
        motif_df = pd.DataFrame(rows).sort_values(["length", "count"], ascending=[True, False])
    else:
        motif_df = pd.DataFrame(columns=["ngram", "count", "length"])
    motif_df.to_csv(args.motifs, index=False)

    print(f"Wrote {num_sequences} sequences to {args.output}")
    print(f"Top motifs written to {args.motifs}")


if __name__ == "__main__":
    main()
