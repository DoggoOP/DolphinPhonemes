#!/usr/bin/env python3
"""
Extract pretrained audio embeddings for each segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.io.load_segments import load_segments
from src.io.audio_loader import load_segment_audio
from src.embeddings.pretrained import AudioEmbedder, EmbeddingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract wav2vec embeddings for segments.")
    parser.add_argument("--segments", type=Path, default=Path("data/segments.csv"))
    parser.add_argument("--audio-root", type=Path, default=Path("data/Whistle_Signals"))
    parser.add_argument("--model-name", type=str, default="facebook/wav2vec2-base-960h")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=Path, default=Path("data/processed/segment_embeddings.npy"))
    parser.add_argument("--index", type=Path, default=Path("data/processed/segment_embeddings_index.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_segments(args.segments)
    embedder = AudioEmbedder(EmbeddingConfig(model_name=args.model_name, device=args.device))

    embeddings = []
    index_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Embedding segments"):
        clip_id = row["clip_id"]
        t0 = float(row["t0"])
        t1 = float(row["t1"])
        audio, sr = load_segment_audio(clip_id, t0, t1, args.audio_root)
        emb = embedder.embed(audio, sr)
        embeddings.append(emb)
        index_rows.append({"clip_id": clip_id, "segment_id": row["segment_id"]})

    embeddings = np.stack(embeddings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings)

    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(args.index, index=False)

    print(f"Saved embeddings to {args.output} with shape {embeddings.shape}")


if __name__ == "__main__":
    main()
