#!/bin/bash
#SBATCH -J tinygpt_ddp_1node
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 3
#SBATCH -t 00:30:00
#SBATCH -A <your_allocation>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Phase 2: One node, 3 GPUs (Lonestar6 A100 nodes have 3 GPUs each)
# Domain decomposition: data-parallel sharding across 3 ranks
# Execution model: DDP all-reduce after each backward pass

mkdir -p logs results
source .venv/bin/activate

export OMP_NUM_THREADS=8
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500
export WORLD_SIZE=3

# ibrun: TACC-recommended MPI launcher (not mpirun)
# SLURM_PROCID  = global MPI rank  (→ RANK)
# SLURM_LOCALID = per-node rank    (→ LOCAL_RANK, used for GPU assignment)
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

echo "[ddp_1node] Done. Check results/results.csv"
