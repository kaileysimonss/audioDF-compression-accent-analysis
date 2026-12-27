"""AASIST (Jung et al., 2022), from the authors' repository and released weights."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import torch

from src.evaluation.config import REPO_ROOT

FOLDER = REPO_ROOT / "models" / "aasist"
REAL, FAKE = 1, 0   # the repository labels bonafide as 1 (data_utils.py) and scores with output 1 (main.py)


def load_model(device: str):
    repo = FOLDER / "repo"
    spec = importlib.util.spec_from_file_location("aasist_network", repo / "models" / "AASIST.py")
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    settings = json.loads((repo / "config" / "AASIST.conf").read_text())["model_config"]
    model = network.Model(settings)
    weights = torch.load(FOLDER / "AASIST.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def score_clip(model, audio: np.ndarray) -> float:
    """fake logit - real logit: higher = more likely fake."""
    x = torch.from_numpy(np.ascontiguousarray(audio))[None].to(next(model.parameters()).device)
    _, logits = model(x)
    return float(logits[0, FAKE] - logits[0, REAL])
