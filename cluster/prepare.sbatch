#!/bin/bash
# Steps 1-2: download the data, make the manifest, apply the codecs. No GPU needed.
#   sbatch cluster/prepare.sbatch
# Resumable: submit it again if it stops.
#SBATCH --job-name=accent_prepare
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -eo pipefail   # no -u: conda's and module's own scripts use unset variables
module load miniforge/26.7.2-0
eval "$(conda shell.bash hook)"
conda activate accentdf
# Ignore any other Python environment that was active in the shell this was started from
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
[[ "$(command -v python)" == */accentdf/bin/python ]] || { echo "Wrong Python: $(command -v python)"; exit 1; }
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
python -m src.data.download --workers 8
# The manifest is made once. If it's already there (or came with git pull), it's kept.
[ -f data/interim/manifest.csv ] || python -m src.data.make_manifest
python -m src.codecs.apply_codecs
