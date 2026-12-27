"""Reading clips and fixing their length, the same way for every model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
WINDOW = 64600   # about 4.04 s: the input length in both models' own evaluation code


def load_clip(path: str | Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE or audio.shape[1] != 1:
        raise ValueError(f"{path}: expected 16 kHz mono, got {rate} Hz with {audio.shape[1]} channels.")
    return audio[:, 0]


def fix_length(audio: np.ndarray, length: int = WINDOW) -> np.ndarray:
    """First `length` samples; shorter clips are repeated. Same as pad() in both model repositories."""
    if len(audio) == 0:
        raise ValueError("Empty clip.")
    if len(audio) >= length:
        return audio[:length]
    return np.tile(audio, length // len(audio) + 1)[:length]
