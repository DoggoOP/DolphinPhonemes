"""
Functions for extracting pretrained audio embeddings (wav2vec2/HuBERT).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch
import torchaudio
from transformers import AutoModel, AutoProcessor


@dataclass
class EmbeddingConfig:
    model_name: str = "facebook/wav2vec2-base-960h"
    device: str = "cpu"


class AudioEmbedder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.processor = AutoProcessor.from_pretrained(config.model_name)
        self.model = AutoModel.from_pretrained(config.model_name)
        self.model.to(config.device)
        self.model.eval()
        self.target_sr = self.processor.feature_extractor.sampling_rate

    def _resample(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        if sr == self.target_sr:
            return waveform
        tensor = torch.from_numpy(waveform).float().unsqueeze(0)
        resampler = torchaudio.transforms.Resample(sr, self.target_sr)
        resampled = resampler(tensor).squeeze(0).numpy()
        return resampled

    @torch.no_grad()
    def embed(self, waveform: np.ndarray, sr: int) -> np.ndarray:
        """
        Compute the mean pooled embedding for a waveform.
        """
        if len(waveform) == 0:
            return np.zeros(self.model.config.hidden_size, dtype=np.float32)
        waveform = self._resample(waveform, sr)
        min_len = 400
        if len(waveform) < min_len:
            waveform = np.pad(waveform, (0, min_len - len(waveform)))
        inputs = self.processor(
            waveform,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        hidden = outputs.last_hidden_state.mean(dim=1)
        return hidden.squeeze(0).cpu().numpy()


__all__ = ["AudioEmbedder", "EmbeddingConfig"]
