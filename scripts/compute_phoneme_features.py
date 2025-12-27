#!/usr/bin/env python3
"""
Compute phoneme-inspired spectral features for every segment.

Outputs:
    data/processed/phoneme_features.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.io.load_segments import load_segments
from src.io.audio_loader import load_segment_audio
from src.features.phoneme_features import compute_phoneme_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute phoneme-aware features.")
    parser.add_argument("--segments", type=Path, default=Path("data/segments.csv"))
    parser.add_argument("--audio-root", type=Path, default=Path("data/Whistle_Signals"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/processed/phoneme_features.parquet")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_segments(args.segments)[["clip_id", "segment_id", "t0", "t1"]]

    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Phoneme features"):
        clip_id = row["clip_id"]
        segment_id = row["segment_id"]
        audio, sr = load_segment_audio(clip_id, float(row["t0"]), float(row["t1"]), args.audio_root)
        features = compute_phoneme_features(audio, sr)
        features.update({"clip_id": clip_id, "segment_id": segment_id})
        rows.append(features)

    feature_df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(args.output, index=False)
    print(f"Saved phoneme features to {args.output}")


if __name__ == "__main__":
    main()
