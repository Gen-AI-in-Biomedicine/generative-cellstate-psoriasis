#!/bin/bash
# Template for GPU jobs (scVI baseline week 3, scNODE baseline week 4).
# The proposal budgets a 32 GB GPU; on Bridges-2 that is a V100-32GB on GPU-shared.
# Confirm the GPU type string with `sinfo -p GPU-shared -o "%G"`.
#SBATCH -J pso-gpu
#SBATCH -p GPU-shared
#SBATCH -N 1
#SBATCH --gpus=v100-32:1
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -A cis260266p

set -euo pipefail
# Class storage, set explicitly: $PROJECT points at a different (lab) allocation for this user.
CLASS_DIR="${CLASS_DIR:-/ocean/projects/cis260266p/$USER}"
module load anaconda3
source activate "$CLASS_DIR/envs/psor"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
nvidia-smi

python "$@"     # usage: sbatch psc/gpu_template.slurm scripts/06_scvi_baseline.py --arg ...
