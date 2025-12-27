"""
Contour-shape clustering utilities using normalized 50-sample contours.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

try:
    import hdbscan  # type: ignore
except ImportError:  # pragma: no cover
    hdbscan = None


@dataclass
class ContourClusterResult:
    labels: np.ndarray
    reducer: Optional[PCA]
    scaler: StandardScaler
    model: object
    prototypes: Dict[int, np.ndarray]


def _compute_prototypes(contours: np.ndarray, labels: np.ndarray) -> Dict[int, np.ndarray]:
    prototypes: Dict[int, np.ndarray] = {}
    for cluster_id in sorted(np.unique(labels[labels >= 0])):
        mask = labels == cluster_id
        prototypes[int(cluster_id)] = contours[mask].mean(axis=0)
    return prototypes


def cluster_contours(
    contours: np.ndarray,
    method: str = "hdbscan",
    n_clusters: int = 20,
    min_cluster_size: int = 50,
    n_components: int = 10,
) -> ContourClusterResult:
    """
    Cluster normalized contour shapes via PCA + clustering.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(contours)

    reducer: Optional[PCA] = None
    reduced = scaled
    if n_components and n_components < scaled.shape[1]:
        reducer = PCA(n_components=n_components, random_state=42)
        reduced = reducer.fit_transform(scaled)

    method = method.lower()
    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, random_state=42)
        labels = model.fit_predict(reduced)
    elif method == "hdbscan":
        if hdbscan is None:
            raise ImportError("hdbscan is not installed.")
        model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
        labels = model.fit_predict(reduced)
    else:
        raise ValueError(f"Unsupported method: {method}")

    prototypes = _compute_prototypes(contours, labels)
    return ContourClusterResult(
        labels=labels,
        reducer=reducer,
        scaler=scaler,
        model=model,
        prototypes=prototypes,
    )


__all__ = ["cluster_contours", "ContourClusterResult"]
