#!/usr/bin/env python3
"""
Cluster pretrained segment embeddings and compare against feature clusters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    import hdbscan  # type: ignore
except ImportError:
    hdbscan = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster segment embeddings.")
    parser.add_argument("--embeddings", type=Path, default=Path("data/processed/segment_embeddings.npy"))
    parser.add_argument("--index", type=Path, default=Path("data/processed/segment_embeddings_index.csv"))
    parser.add_argument("--method", choices=["kmeans", "hdbscan"], default="hdbscan")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--min-cluster-size", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("data/interim/embedding_clusters.csv"))
    parser.add_argument("--model-output", type=Path, default=Path("models/embedding_clusters.joblib"))
    parser.add_argument("--summary", type=Path, default=Path("models/embedding_cluster_summary.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embeddings = np.load(args.embeddings)
    index_df = pd.read_csv(args.index)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(embeddings)

    if args.method == "kmeans":
        model = KMeans(n_clusters=args.k, random_state=42)
        labels = model.fit_predict(scaled)
    else:
        if hdbscan is None:
            raise ImportError("Install hdbscan to use this method.")
        model = hdbscan.HDBSCAN(min_cluster_size=args.min_cluster_size)
        labels = model.fit_predict(scaled)

    index_df = index_df.copy()
    index_df["embedding_cluster"] = labels
    args.output.parent.mkdir(parents=True, exist_ok=True)
    index_df.to_csv(args.output, index=False)

    joblib.dump({"scaler": scaler, "model": model}, args.model_output)
    summary = {"num_clusters": int(index_df["embedding_cluster"].nunique()), "counts": index_df["embedding_cluster"].value_counts().to_dict()}
    with args.summary.open("w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Embedding clusters saved to {args.output}")


if __name__ == "__main__":
    main()
