#!/bin/bash
#SBATCH --job-name=histoscale-tiles
#SBATCH --array=0-15
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
python scripts/tile_slides.py --manifest data/manifests/slides.csv \
  --output data/processed/tiles --workers 8 \
  --shard "$SLURM_ARRAY_TASK_ID" --shards 16
