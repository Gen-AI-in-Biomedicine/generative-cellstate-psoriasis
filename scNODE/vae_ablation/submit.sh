#!/bin/bash
# Write the task list for a run and submit it to SLURM as one job array.
#
# Usage:
#   ./submit.sh RUN_NAME [options for "run_vae_ablation.py plan"]
#
# Examples:
#   ./submit.sh main                    # reduced design, 25 tasks
#   ./submit.sh main --design full      # every config at every latent size, 45 tasks
#   ./submit.sh smoke --split-names tp_holdout_d3 --configs baseline --latent-dims 32 \
#                     --seeds 0 --epochs 1 --iters 10 --pretrain-iters 20
#   MAX_PARALLEL=5 ./submit.sh main     # run at most 5 tasks at once (default 10)
#
# Uses the python of whatever env is active, or set PY=/path/to/python.
# Results go to vae_ablation/runs/RUN_NAME/results/. Running the same command again
# only redoes tasks that don't have results yet.

set -eo pipefail
cd "$(dirname "$0")"

RUN_NAME="${1:?usage: ./submit.sh RUN_NAME [plan options]}"
shift
RUN_DIR="$(pwd)/runs/${RUN_NAME}"
PY="${PY:-$(command -v python)}"
MAX_PARALLEL="${MAX_PARALLEL:-10}"

# Check the env has everything before submitting anything
if ! "$PY" -c "import torch, torchdiffeq, geomloss, ot, scanpy, skmisc"; then
    echo "ERROR: $PY is missing a package (needs torch, torchdiffeq, geomloss, POT, scanpy, scikit-misc)"
    exit 1
fi
echo "Using python: $PY"

mkdir -p "$RUN_DIR" logs
N_TASKS=$(cd .. && "$PY" vae_ablation/run_vae_ablation.py plan --out-dir "$RUN_DIR" "$@")

echo "Submitting $N_TASKS tasks for run '$RUN_NAME' (at most $MAX_PARALLEL at once)"
sbatch --export=ALL,PY="$PY" --array=0-$((N_TASKS - 1))%"$MAX_PARALLEL" job.sbatch "$RUN_DIR"
