#!/bin/bash
#SBATCH --job-name=histoscale-infer
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
# slides.txt: one verified slide path per line, no header. Adjust array bounds to count.
mapfile -t SLIDES < data/manifests/slides.txt
SLIDE="${SLIDES[$SLURM_ARRAY_TASK_ID]:?Missing slide for array index}"
python infer_wsi.py --slide "$SLIDE" --checkpoint runs/bcss_attention/best.pt \
  --output "runs/inference/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" --device cuda
