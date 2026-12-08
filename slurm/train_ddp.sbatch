#!/bin/bash
#SBATCH --job-name=histoscale-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS=4
CONFIG="${CONFIG:-configs/bcss.yaml}"
GPUS="${GPUS:-4}"
torchrun --standalone --nnodes=1 --nproc-per-node="$GPUS" train.py --config "$CONFIG"
