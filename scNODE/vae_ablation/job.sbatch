#!/bin/bash
# One task of the job array: one split, config and latent size, trained for each seed.
# Don't submit this directly; submit.sh fills in the array size and the python to use.
#
#SBATCH -J vae-ablation
#SBATCH -A bjvz-delta-gpu
#SBATCH -p gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%A_%a.out
#SBATCH -e logs/%x_%A_%a.err

set -eo pipefail
RUN_DIR="$1"
PY="${PY:?PY is not set. Submit with ./submit.sh}"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TQDM_DISABLE=1   # no progress bars in the logs

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# submit.sh submits from scNODE/vae_ablation/, so this goes to scNODE/
cd "$SLURM_SUBMIT_DIR/.."
"$PY" vae_ablation/run_vae_ablation.py run --manifest "$RUN_DIR/manifest.json"
