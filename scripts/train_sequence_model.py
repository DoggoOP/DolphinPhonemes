#!/usr/bin/env python3
"""
Train a transformer language model on symbol sequences.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.sequences.dataset import (
    build_vocab,
    encode_sequence,
    NextTokenDataset,
    collate_batch,
)
from src.models.sequence_model import SymbolTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train symbol sequence model.")
    parser.add_argument("--sequences", type=Path, default=Path("data/interim/sequences.jsonl"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-output", type=Path, default=Path("models/sequence_model.pt"))
    parser.add_argument("--vocab-output", type=Path, default=Path("models/sequence_vocab.json"))
    parser.add_argument("--min-sequence-length", type=int, default=5)
    parser.add_argument("--min-unique-symbols", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    return parser.parse_args()


def load_sequences(path: Path):
    records = []
    with path.open() as fh:
        for line in fh:
            records.append(json.loads(line))
    return records


def main() -> None:
    args = parse_args()
    records = load_sequences(args.sequences)
    sequences = [
        rec["symbols"]
        for rec in records
        if len(rec["symbols"]) >= args.min_sequence_length
        and len(set(rec["symbols"])) >= args.min_unique_symbols
    ]
    if not sequences:
        raise SystemExit("No sequences meet the minimum length/uniqueness criteria.")
    vocab = build_vocab(sequences)
    encoded = [encode_sequence(seq, vocab) for seq in sequences]

    dataset = NextTokenDataset(encoded, block_size=args.block_size)
    val_size = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, pad_id=vocab["<pad>"]),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_id=vocab["<pad>"]),
    )

    model = SymbolTransformer(
        vocab_size=len(vocab),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.ffn_dim,
        dropout=args.dropout,
    ).to(args.device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def run_epoch(loader, train=True):
        model.train(train)
        total_loss = 0.0
        total_tokens = 0
        for contexts, targets in loader:
            contexts = contexts.to(args.device)
            targets = targets.to(args.device)
            if train:
                optimizer.zero_grad()
            logits = model(contexts)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            total_loss += loss.item() * contexts.size(0)
            total_tokens += contexts.size(0)
        return total_loss / max(1, total_tokens)

    best_val = float("inf")
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(train_loader, train=True)
        val_loss = run_epoch(val_loader, train=False)
        print(f"Epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict()

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state or model.state_dict(), args.model_output)
    with args.vocab_output.open("w") as fh:
        json.dump(vocab, fh, indent=2)
    print(f"Model saved to {args.model_output}")


if __name__ == "__main__":
    main()
