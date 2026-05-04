#!/bin/bash
#SBATCH -J tinygpt_1gpu
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:20:00
#SBATCH -A <your_allocation>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Phase 1: Single-GPU baseline
# Purpose: prove the code runs, GPU is visible, loss decreases.
# Also used as the CORRECTNESS REFERENCE for distributed comparison.

mkdir -p logs results
source .venv/bin/activate

export OMP_NUM_THREADS=8

echo "[single_gpu] Starting correctness reference run..."
python train.py \
    --max_steps 30 \
    --batch_size 16 \
    --seq_len 128 \
    --seed 1234 \
    --use_omp_preprocess \
    --log_interval 5

echo "[single_gpu] Done. Results in results/results.csv"
