#!/bin/bash
# CPU pipeline: QC -> annotation -> splits -> PCA baselines.
# The class allocation (cis260266p) is GPU-only, so this runs on GPU-shared even though
# it barely touches the GPU: one V100 slice comes with a share of the node's CPUs and RAM.
# It is billed in GPU SUs from the WHOLE CLASS's pool, so keep the time limit tight.
#SBATCH -J pso-preprocess
#SBATCH -A cis260266p
#SBATCH -p GPU-shared
#SBATCH -N 1
#SBATCH --gpus=v100-32:1
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
# Class storage, set explicitly: $PROJECT points at a different (lab) allocation for this user.
CLASS_DIR="${CLASS_DIR:-/ocean/projects/cis260266p/$USER}"
module load anaconda3
source activate "$CLASS_DIR/envs/psor"
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

python scripts/02_load_qc.py
python scripts/03_annotate.py
python scripts/04_make_splits.py
python scripts/05_pca_baselines.py --splits tp_holdout_d3 forecast_d14 lopo_all --seeds 3
