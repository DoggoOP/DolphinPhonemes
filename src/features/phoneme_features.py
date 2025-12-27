"""
Feature extraction helpers inspired by the hypothesized dolphin phoneme chart.

Each segment is represented by a set of acoustic descriptors derived from the
time-domain waveform and STFT-based spectra. These features can be merged with
existing slope/range metrics to drive phoneme-aware clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import librosa
import numpy as np


@dataclass
class PhonemeFeatureConfig:
    sample_rate: int = 192_000
    n_fft: int = 2048
    hop_length: int = 512


def _safe_mean(array: np.ndarray) -> float:
    return float(np.mean(array)) if array.size else 0.0


def compute_phoneme_features(
    waveform: np.ndarray,
    sr: int,
    config: PhonemeFeatureConfig | None = None,
) -> Dict[str, float]:
    """
    Compute a dictionary of spectral + temporal descriptors for a segment.
    """
    if config is None:
        config = PhonemeFeatureConfig()

    if waveform.size == 0:
        waveform = np.zeros(config.n_fft, dtype=np.float32)

    if waveform.size < config.n_fft:
        pad = config.n_fft - waveform.size
        waveform = np.pad(waveform, (0, pad), mode="constant")

    if sr != config.sample_rate:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=config.sample_rate)
        sr = config.sample_rate

    zcr = librosa.feature.zero_crossing_rate(
        waveform, frame_length=config.n_fft, hop_length=config.hop_length
    )
    centroid = librosa.feature.spectral_centroid(
        y=waveform, sr=sr, n_fft=config.n_fft, hop_length=config.hop_length
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=waveform, sr=sr, n_fft=config.n_fft, hop_length=config.hop_length
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=waveform, sr=sr, n_fft=config.n_fft, hop_length=config.hop_length, roll_percent=0.85
    )
    contrast = librosa.feature.spectral_contrast(
        y=waveform, sr=sr, n_fft=config.n_fft, hop_length=config.hop_length
    )
    flatness = librosa.feature.spectral_flatness(
        y=waveform, n_fft=config.n_fft, hop_length=config.hop_length
    )
    rms = librosa.feature.rms(y=waveform, frame_length=config.n_fft, hop_length=config.hop_length)

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=5,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=30,
        fmax=sr,
    )

    onset_env = librosa.onset.onset_strength(
        y=waveform, sr=sr, hop_length=config.hop_length, aggregate=np.median
    )

    features = {
        "zcr_mean": _safe_mean(zcr),
        "centroid_mean": _safe_mean(centroid),
        "bandwidth_mean": _safe_mean(bandwidth),
        "rolloff_mean": _safe_mean(rolloff),
        "contrast_mean": _safe_mean(contrast),
        "flatness_mean": _safe_mean(flatness),
        "rms_mean": _safe_mean(rms),
        "onset_strength_mean": float(np.mean(onset_env)) if onset_env.size else 0.0,
    }

    for i in range(mfcc.shape[0]):
        features[f"mfcc_mean_{i+1}"] = _safe_mean(mfcc[i])

    return features


__all__ = ["compute_phoneme_features", "PhonemeFeatureConfig"]
