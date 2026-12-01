#!/bin/bash
# scNODE loss ablations on NCSA Delta: 4 runs x 6 splits = 24 array tasks, one (run, split) pair each.
# Submit from data_benchmarking/:   mkdir -p logs && sbatch psc/scnode_ablations.slurm
# Set PY, PSO_DATA_ROOT and PSO_RESULTS_ROOT below (or export them before sbatch).
#SBATCH -A bjvz-delta-gpu
#SBATCH -p gpuA40x4,gpuA100x4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH -t 02:00:00
#SBATCH -J scnode_abl
#SBATCH -o logs/scnode_abl-%A_%a.out
#SBATCH --array=0-23

PY=${PY:-/projects/bjvz/sdhanuka/envs/psor/bin/python}
export PSO_DATA_ROOT=${PSO_DATA_ROOT:-/projects/bjvz/sdhanuka/psoriasis-data-root}
export PSO_RESULTS_ROOT=${PSO_RESULTS_ROOT:-$PWD/results}

ABLATIONS=(
  ""                                  # control: plain scNODE (MSE, blur 0.05, no alignment)
  "--recon-loss nb"                   # Negative Binomial reconstruction loss
  "--align-coeff 0.1"                 # non-lesional alignment loss
  "--blur 0.01"                       # sharper Sinkhorn matching
)
SPLITS=(tp_holdout_d3 forecast_d14 lopo_P1 lopo_P2 lopo_P4 lopo_P5)

A=${ABLATIONS[$((SLURM_ARRAY_TASK_ID / ${#SPLITS[@]}))]}
S=${SPLITS[$((SLURM_ARRAY_TASK_ID % ${#SPLITS[@]}))]}
echo "ablation: [${A}]  split: ${S}"
$PY scripts/10_scnode.py --splits "$S" $A --threads "$SLURM_CPUS_PER_TASK"
