#!/bin/bash
# Step 3: score every clip with both detectors.
#   sbatch cluster/score.sbatch --limit 20 --out results/scores/trial.csv    # trial run first
#   sbatch cluster/score.sbatch                                              # everything
# Resumable: submit it again if it hits the time limit.
#SBATCH --job-name=accent_score
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -eo pipefail   # no -u: conda's and module's own scripts use unset variables
module load miniforge/26.7.2-0
eval "$(conda shell.bash hook)"
conda activate accentdf
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m src.inference.run_inference --device cuda "$@"
