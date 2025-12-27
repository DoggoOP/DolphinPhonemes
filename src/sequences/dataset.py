"""
Utilities for converting symbol sequences into tokenized datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def build_vocab(sequences: List[List[str]], min_freq: int = 1) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for seq in sequences:
        for symbol in seq:
            counts[symbol] = counts.get(symbol, 0) + 1
    vocab = {"<pad>": 0, "<unk>": 1}
    for symbol, count in counts.items():
        if count >= min_freq:
            vocab.setdefault(symbol, len(vocab))
    return vocab


def encode_sequence(sequence: List[str], vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(symbol, vocab["<unk>"]) for symbol in sequence]


class NextTokenDataset(Dataset):
    """
    Dataset returning (context, target) pairs for next-token prediction.
    """

    def __init__(self, encoded_sequences: List[List[int]], block_size: int = 64):
        self.data = []
        for seq in encoded_sequences:
            if len(seq) < 2:
                continue
            for i in range(1, len(seq)):
                start = max(0, i - block_size)
                context = seq[start:i]
                target = seq[i]
                self.data.append((context, target))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        context, target = self.data[idx]
        context_tensor = torch.tensor(context, dtype=torch.long)
        target_tensor = torch.tensor(target, dtype=torch.long)
        return context_tensor, target_tensor


def collate_batch(batch, pad_id: int = 0):
    contexts, targets = zip(*batch)
    lengths = [len(ctx) for ctx in contexts]
    max_len = max(lengths)
    padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    for i, ctx in enumerate(contexts):
        padded[i, -len(ctx) :] = ctx
    targets = torch.stack(targets)
    return padded, targets


__all__ = ["build_vocab", "encode_sequence", "NextTokenDataset", "collate_batch"]
