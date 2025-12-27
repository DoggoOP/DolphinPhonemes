#!/usr/bin/env python3
"""
Phase 2 clustering driver.

Loads segment metadata + contours, runs feature-based and contour-based clustering,
and writes outputs (cluster labels, summaries, optional model artifacts).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.io.load_segments import load_segments, sanity_checks
from src.io.load_contours import load_contours, standardize_contours
from src.clustering.feature_cluster import cluster_features, FEATURE_COLUMNS
from src.clustering.contour_cluster import cluster_contours


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run feature + contour clustering.")
    parser.add_argument("--segments", type=Path, default=Path("data/segments.csv"))
    parser.add_argument("--contours", type=Path, default=Path("data/contours.json"))
    parser.add_argument(
        "--phoneme-features",
        type=Path,
        default=None,
        help="Optional parquet of phoneme-inspired features to merge before clustering.",
    )
    parser.add_argument(
        "--feature-columns",
        type=str,
        default=None,
        help="Comma-separated feature column names to use. Defaults to base metrics (and any merged phoneme features).",
    )
    parser.add_argument("--feature-method", choices=["hdbscan", "kmeans"], default="hdbscan")
    parser.add_argument("--feature-k", type=int, default=20, help="k for KMeans when feature-method=kmeans")
    parser.add_argument("--feature-min-cluster-size", type=int, default=50)
    parser.add_argument("--contour-method", choices=["hdbscan", "kmeans"], default="hdbscan")
    parser.add_argument("--contour-k", type=int, default=20)
    parser.add_argument("--contour-min-cluster-size", type=int, default=50)
    parser.add_argument("--contour-components", type=int, default=10, help="PCA components for contour clustering")
    parser.add_argument("--output", type=Path, default=Path("data/interim/segment_clusters.csv"))
    parser.add_argument("--feature-model", type=Path, default=Path("models/feature_clusters.joblib"))
    parser.add_argument("--contour-model", type=Path, default=Path("models/contour_clusters.joblib"))
    parser.add_argument("--summary", type=Path, default=Path("models/alphabet_summary.json"))
    return parser.parse_args()


def summarize(df: pd.DataFrame, feature_columns: list[str]) -> dict:
    summary = {
        "num_segments": len(df),
        "feature_clusters": int(df["feature_cluster"].nunique()),
        "contour_clusters": int(df["contour_cluster"].nunique()),
        "feature_counts": df["feature_cluster"].value_counts().to_dict(),
        "contour_counts": df["contour_cluster"].value_counts().to_dict(),
        "features": feature_columns,
    }
    return summary


def main() -> None:
    args = parse_args()

    df = load_segments(args.segments)
    sanity_checks(df)
    contours = load_contours(args.contours)
    if len(contours) != len(df):
        raise ValueError("Segment and contour counts do not match.")

    feature_columns = FEATURE_COLUMNS.copy()

    if args.phoneme_features:
        phoneme_df = pd.read_parquet(args.phoneme_features)
        df = df.merge(phoneme_df, on=["clip_id", "segment_id"], how="left")
        phoneme_cols = [c for c in phoneme_df.columns if c not in {"clip_id", "segment_id"}]
        feature_columns.extend(phoneme_cols)

    if args.feature_columns:
        feature_columns = [col.strip() for col in args.feature_columns.split(",") if col.strip()]

    feature_res = cluster_features(
        df,
        feature_columns=feature_columns,
        method=args.feature_method,
        n_clusters=args.feature_k,
        min_cluster_size=args.feature_min_cluster_size,
    )

    standardized = standardize_contours(contours)
    contour_res = cluster_contours(
        standardized,
        method=args.contour_method,
        n_clusters=args.contour_k,
        min_cluster_size=args.contour_min_cluster_size,
        n_components=args.contour_components,
    )

    df = df.copy()
    df["feature_cluster"] = feature_res.labels
    df["contour_cluster"] = contour_res.labels

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    feature_res_dict = {
        "scaler": feature_res.scaler,
        "model": feature_res.model,
        "centroids": feature_res.centroids,
        "silhouette": feature_res.silhouette,
    }
    contour_res_dict = {
        "scaler": contour_res.scaler,
        "reducer": contour_res.reducer,
        "model": contour_res.model,
        "prototypes": contour_res.prototypes,
    }

    args.feature_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(feature_res_dict, args.feature_model)
    joblib.dump(contour_res_dict, args.contour_model)

    summary = summarize(df, feature_columns)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Feature clusters: {summary['feature_clusters']}")
    print(f"Contour clusters: {summary['contour_clusters']}")
    print(f"Wrote segment clusters to {args.output}")


if __name__ == "__main__":
    main()
