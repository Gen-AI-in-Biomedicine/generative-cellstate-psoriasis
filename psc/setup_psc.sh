#!/usr/bin/env bash
# One-time setup on PSC Bridges-2. Run from a login node:  bash psc/setup_psc.sh
# Keep data and envs in the class project space (Ocean storage), not $HOME (small quota).
# $PROJECT is NOT used: on this account it points at a different (lab) allocation.
# Allocation: cis260266p (11-781 class, GPU-only; Ocean space is shared by the whole class)
set -euo pipefail

CLASS_DIR="${CLASS_DIR:-/ocean/projects/cis260266p/$USER}"
mkdir -p "$CLASS_DIR"
echo "Using class space: $CLASS_DIR"

module load anaconda3
mkdir -p "$CLASS_DIR/envs" "$CLASS_DIR/psoriasis/data" "$CLASS_DIR/psoriasis/results"

if [ ! -d "$CLASS_DIR/envs/psor" ]; then
  conda env create -f env/environment.yml -p "$CLASS_DIR/envs/psor"
fi

cat <<EOF

Add these to ~/.bashrc so every job and script finds the class space:
  export CLASS_DIR=$CLASS_DIR
  export PSO_DATA_ROOT=$CLASS_DIR/psoriasis/data
  export PSO_RESULTS_ROOT=$CLASS_DIR/psoriasis/results

Then:
  bash scripts/01_download_gse228421.sh      # on the login node (network access)
  sbatch psc/preprocess.slurm                # QC -> annotation -> splits -> PCA baselines
EOF
