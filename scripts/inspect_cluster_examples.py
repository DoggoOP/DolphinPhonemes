#!/usr/bin/env python3
"""
Inspect sample segments for a given cluster id to assist with phoneme labeling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List sample segments for a cluster.")
    parser.add_argument("--clusters", type=Path, default=Path("data/interim/segment_clusters.csv"))
    parser.add_argument("--cluster-id", type=int, required=False, help="Feature cluster id to inspect.")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--summary", action="store_true", help="Print cluster counts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.clusters)

    if args.summary or args.cluster_id is None:
        counts = df["feature_cluster"].value_counts().sort_index()
        print("Feature cluster counts:")
        print(counts)
        if args.cluster_id is None:
            return

    subset = df[df["feature_cluster"] == args.cluster_id]
    if subset.empty:
        print(f"No rows found for feature_cluster={args.cluster_id}")
        return

    samples = subset.head(args.num_samples)
    print(f"Showing {len(samples)} segments from cluster {args.cluster_id}:")
    print(samples[["clip_id", "segment_id", "t0", "t1", "feature_cluster", "contour_cluster"]])


if __name__ == "__main__":
    main()
