"""
Load normalized contour arrays exported from Wolfram.

The default format is a JSON array of arrays, where each entry contains the
50-sample normalized contour for a single segment. Segments and contours are
assumed to be aligned by index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np


def load_contours(path: Path | str = Path("data/contours.json")) -> np.ndarray:
    """Load contour arrays into a NumPy array of shape (n_segments, 50)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open() as fh:
        data = json.load(fh)
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 50:
        raise ValueError(f"Expected contour array of shape (N, 50); got {arr.shape}")
    return arr


def standardize_contours(contours: np.ndarray) -> np.ndarray:
    """
    Normalize each contour to zero mean / unit variance to emphasize shape.

    Adds a small epsilon to avoid division by zero for flat contours.
    """
    eps = 1e-6
    means = contours.mean(axis=1, keepdims=True)
    stds = contours.std(axis=1, keepdims=True) + eps
    return (contours - means) / stds


__all__ = ["load_contours", "standardize_contours"]
