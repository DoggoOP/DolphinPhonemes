"""
Feature-based clustering utilities for dolphin whistle segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    import hdbscan  # type: ignore
except ImportError:  # pragma: no cover
    hdbscan = None


FEATURE_COLUMNS = [
    "mean_kHz",
    "range_kHz",
    "slope",
    "duration_s",
    "delta_kHz",
    "mad_kHz",
]


@dataclass
class FeatureClusterResult:
    labels: np.ndarray
    scaler: StandardScaler
    model: object
    centroids: Dict[int, np.ndarray]
    silhouette: Optional[float]


def _compute_centroids(
    df: pd.DataFrame, labels: np.ndarray, feature_columns: list[str] | None = None
) -> Dict[int, np.ndarray]:
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS
    centroids: Dict[int, np.ndarray] = {}
    valid = labels >= 0
    for cluster_id in sorted(np.unique(labels[valid])):
        mask = labels == cluster_id
        centroids[int(cluster_id)] = df.loc[mask, feature_columns].mean().values
    return centroids


def cluster_features(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    method: str = "hdbscan",
    n_clusters: int = 20,
    min_cluster_size: int = 50,
    random_state: int = 42,
) -> FeatureClusterResult:
    """
    Cluster interpretable features with either KMeans or HDBSCAN.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS
    features = df[feature_columns].values
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    method = method.lower()
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, random_state=random_state)
        labels = model.fit_predict(scaled)
    elif method == "hdbscan":
        if hdbscan is None:
            raise ImportError("hdbscan is not installed.")
        model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
        labels = model.fit_predict(scaled)
    else:
        raise ValueError(f"Unsupported clustering method: {method}")

    silhouette = None
    if len(set(labels)) > 1 and (labels >= 0).any():
        try:
            mask = labels >= 0
            silhouette = silhouette_score(scaled[mask], labels[mask])
        except Exception:  # pragma: no cover - ignore failures
            silhouette = None

    centroids = _compute_centroids(df, labels, feature_columns)
    return FeatureClusterResult(
        labels=labels,
        scaler=scaler,
        model=model,
        centroids=centroids,
        silhouette=silhouette,
    )


__all__ = ["cluster_features", "FeatureClusterResult", "FEATURE_COLUMNS"]
