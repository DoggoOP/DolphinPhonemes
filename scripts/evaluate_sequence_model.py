#!/usr/bin/env python3
"""
Evaluate a trained sequence model and highlight surprising transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.sequences.dataset import (
    build_vocab,
    encode_sequence,
    NextTokenDataset,
    collate_batch,
)
from src.models.sequence_model import SymbolTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate symbol sequence model.")
    parser.add_argument("--sequences", type=Path, default=Path("data/interim/sequences.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/sequence_model.pt"))
    parser.add_argument("--vocab", type=Path, default=Path("models/sequence_vocab.json"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args()


def load_sequences(path: Path):
    records = []
    with path.open() as fh:
        for line in fh:
            records.append(json.loads(line))
    return records


def main() -> None:
    args = parse_args()
    vocab = json.loads(args.vocab.read_text())
    inv_vocab = {idx: token for token, idx in vocab.items()}
    records = load_sequences(args.sequences)
    sequences = [rec["symbols"] for rec in records if len(rec["symbols"]) >= 2]
    encoded = [encode_sequence(seq, vocab) for seq in sequences]
    dataset = NextTokenDataset(encoded, block_size=args.block_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_batch(batch, pad_id=vocab["<pad>"]),
    )

    model = SymbolTransformer(vocab_size=len(vocab))
    state = torch.load(args.model, map_location=args.device)
    model.load_state_dict(state)
    model.to(args.device)
    model.eval()

    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    total_tokens = 0
    surprising = []

    with torch.no_grad():
        for contexts, targets in loader:
            contexts = contexts.to(args.device)
            targets = targets.to(args.device)
            logits = model(contexts)
            loss = criterion(logits, targets)
            total_loss += loss.item() * contexts.size(0)
            total_tokens += contexts.size(0)

            probabilities = torch.softmax(logits, dim=-1)
            top_probs, top_indices = probabilities.topk(1, dim=-1)
            match = top_indices.squeeze(-1) != targets
            for ctx, target, prob in zip(contexts[match], targets[match], probabilities[match]):
                context_symbols = [inv_vocab[idx.item()] for idx in ctx if idx.item() != vocab["<pad>"]]
                target_symbol = inv_vocab[target.item()]
                target_prob = prob[target.item()].item()
                surprising.append((target_prob, context_symbols, target_symbol))

    ppl = np.exp(total_loss / max(1, total_tokens))
    print(f"Perplexity: {ppl:.3f}")
    surprising.sort(key=lambda x: x[0])
    print("Most surprising transitions:")
    for prob, context, target in surprising[: args.top_k]:
        print(f"p={prob:.4f}\tcontext={' '.join(context[-10:])}\ttarget={target}")


if __name__ == "__main__":
    main()
