#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=outputs/probe_logs/slurm-%A_%a.out

# One array task per (number of species, species-selection seed).
# 0 species = all eligible species (seed doesn't change which species, so run once).
#
# Run from the repo root:
#   mkdir -p outputs/probe_logs
#   sbatch jobs/probe.sh
N_SPECIES=(25 25 25 100 100 100 0)
SEEDS=(     0  1  2   0   1   2 0)

N=${N_SPECIES[$SLURM_ARRAY_TASK_ID]}
S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
TAG=$([ "$N" -eq 0 ] && echo all || echo "$N")
OUT=outputs/probe_runs/n${TAG}_s${S}

module load uv
source .venv/bin/activate
echo "Task $SLURM_ARRAY_TASK_ID: n_species=$N seed=$S -> $OUT"

python -u scripts/probe.py \
    --headers outputs/audit/headers.csv \
    --out "$OUT" \
    --n-species "$N" \
    --seed "$S" \
    --min-val 1 \
    --max-train-per-species 100000 \
    --mlp-seeds 0 1 2 \
    --num-workers 8
