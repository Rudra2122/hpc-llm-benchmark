#!/bin/bash
#SBATCH -J tinygpt_ddp_2node
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH -n 6
#SBATCH -t 00:40:00
#SBATCH -A <your_allocation>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Phase 3: Two nodes, 6 GPUs (2 nodes × 3 GPUs/node)
# This tests inter-node InfiniBand communication overhead.

mkdir -p logs results
source .venv/bin/activate

export OMP_NUM_THREADS=8
# scontrol extracts the first hostname from the job node list
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=6

ibrun bash -c '
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
python train.py \
    --max_steps 40 \
    --batch_size 16 \
    --seq_len 128 \
    --seed 1234 \
    --use_omp_preprocess \
    --io_mode sharded \
    --log_interval 5
'
