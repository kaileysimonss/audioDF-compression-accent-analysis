"""wav2vec 2.0 XLS-R + AASIST (Tak et al., 2022), LA checkpoint, run from its ONNX export.

The ONNX file holds the same network and weights as the authors' release, so fairseq
(which needs Python 3.7-era packages) isn't required. See the models table in README.md.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

from src.evaluation.config import REPO_ROOT

WEIGHTS = REPO_ROOT / "models" / "ssl" / "w2v2-aasist.onnx"
REAL, FAKE = 1, 0   # output 1 is bonafide, as in the authors' code


def load_model(device: str) -> ort.InferenceSession:
    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()   # finds the CUDA libraries that torch installed
        providers = ["CUDAExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]   # no mps support in ONNX Runtime
    session = ort.InferenceSession(str(WEIGHTS), providers=providers)
    if providers[0] not in session.get_providers():
        raise RuntimeError(f"ONNX Runtime could not use {providers[0]}; it would silently run on the CPU.")
    return session


def score_clip(model: ort.InferenceSession, audio: np.ndarray) -> float:
    """fake logit - real logit: higher = more likely fake."""
    outputs = model.run(None, {model.get_inputs()[0].name: audio[None].astype(np.float32)})
    logits = next(o for o in outputs if o.ndim == 2 and o.shape[1] == 2)
    return float(logits[0, FAKE] - logits[0, REAL])
