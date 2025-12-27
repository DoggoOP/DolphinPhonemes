"""
Utility functions for loading WAV clips and extracting segment audio.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf


def clip_path_from_id(clip_id: str, root: Path) -> Path:
    """
    Map a clip_id like '20211120_102109_192-W-203.72' to its WAV path.
    """
    folder = clip_id.split("-W-")[0]
    return root / folder / f"{clip_id}.wav"


@lru_cache(maxsize=128)
def load_clip(clip_id: str, root: Path) -> Tuple[np.ndarray, int]:
    """
    Load an entire clip as float32 numpy array, caching recent clips.
    """
    path = clip_path_from_id(clip_id, root)
    data, sr = sf.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), sr


def load_segment_audio(
    clip_id: str,
    t0: float,
    t1: float,
    root: Path,
) -> Tuple[np.ndarray, int]:
    """
    Return the audio samples covering [t0, t1) seconds for a given clip.
    """
    clip, sr = load_clip(clip_id, root)
    start = int(max(t0, 0) * sr)
    end = int(min(t1, len(clip) / sr) * sr)
    segment = clip[start:end]
    return segment, sr


__all__ = ["load_segment_audio", "load_clip", "clip_path_from_id"]
