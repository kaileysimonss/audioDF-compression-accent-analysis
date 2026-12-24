#!/bin/bash
# One-time setup on MIT Engaging. Run from the repo root on a login node:
#   bash cluster/setup.sh
# Clone the repo into ~/orcd/scratch first: the audio goes under data/, and home is limited to 200 GB.
set -eo pipefail   # no -u: conda's and module's own scripts use unset variables
module load miniforge/26.7.2-0
eval "$(conda shell.bash hook)"
conda run -n accentdf true 2>/dev/null || conda create -y -q -n accentdf -c conda-forge python=3.11 "ffmpeg>=6"
conda activate accentdf
# Ignore any other Python environment that was active in the shell this was started from
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
[[ "$(command -v python)" == */accentdf/bin/python ]] || { echo "Wrong Python: $(command -v python)"; exit 1; }
pip install -q -r requirements.txt
pip uninstall -q -y onnxruntime 2>/dev/null || true   # the CPU build hides the GPU build
pip install -q "onnxruntime-gpu[cuda,cudnn]"
pip install -q -e .
ffmpeg -hide_banner -encoders 2>/dev/null | grep -E "libopus|pcm_mulaw"
python -m pytest -q src
python -m src.inference.setup_models
pip freeze --exclude-editable > cluster/environment.txt
echo "Setup done."
