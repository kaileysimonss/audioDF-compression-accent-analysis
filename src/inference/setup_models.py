"""Get both detectors into models/, at the exact versions in the README table. Safe to re-run.

    python -m src.inference.setup_models
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import urllib.request
from pathlib import Path

from src.evaluation.config import REPO_ROOT, load_config

AASIST_REPO = "https://github.com/clovaai/aasist"
AASIST_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
AASIST_SHA256 = "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0"
SSL_URL = ("https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST/resolve/"
           "c35ebb46ef941067989ae751d956479e640f6459/w2v2-aasist.onnx")
SSL_SHA256 = "837169def567cd68d94f7b5a6bd7ef55a7b64ea9cec61364944bcb66521e92d3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise SystemExit(f"{path} isn't the expected file. Delete it and run this again.")
    print(f"{path.relative_to(REPO_ROOT)}: ok")


def main() -> None:
    models = REPO_ROOT / load_config()["paths"]["models"]

    repo = models / "aasist" / "repo"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", AASIST_REPO, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", AASIST_COMMIT], check=True)
    weights = models / "aasist" / "AASIST.pth"
    shutil.copyfile(repo / "models" / "weights" / "AASIST.pth", weights)
    check(weights, AASIST_SHA256)

    weights = models / "ssl" / "w2v2-aasist.onnx"
    if not weights.exists():
        print("Downloading the SSL detector (1.3 GB)", flush=True)
        part = weights.with_suffix(".part")
        with urllib.request.urlopen(SSL_URL, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.rename(weights)
    check(weights, SSL_SHA256)


if __name__ == "__main__":
    main()
