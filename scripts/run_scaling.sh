#!/bin/bash
#SBATCH -J tinygpt_scaling
#SBATCH -p gpu-a100-dev
#SBATCH -N 2
#SBATCH -n 6
#SBATCH -t 01:30:00
#SBATCH -A <your_allocation>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ============================================================
# Scaling experiment suite
# ============================================================
# Runs strong scaling, weak scaling, IO-mode comparison,
# and overlap comparison — all writing to results/results.csv
#
# STRONG SCALING
#   Fix global batch = 96.  Vary world_size 1 → 3 → 6.
#   Ideal speedup: linear.  Efficiency = speedup / world_size.
#
# WEAK SCALING
#   Fix per-rank batch = 16.  Vary world_size 1 → 3 → 6.
#   Ideal throughput: flat.  Efficiency loss = communication overhead.
#
# IO MODE
#   For 3-GPU run: compare sharded (parallel read) vs broadcast.
#   Measures the cost of centralised I/O.
#
# OVERLAP
#   For 3-GPU run: compare baseline vs prefetch overlap.
# ============================================================

mkdir -p logs results
source .venv/bin/activate

export OMP_NUM_THREADS=8
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500

COMMON="--seq_len 128 --seed 1234 --use_omp_preprocess --max_steps 40 --log_interval 20"

# ----------------------------------------------------------
# Helper: launch with ibrun for a given world_size
# ----------------------------------------------------------
launch() {
    local WS=$1; shift
    export WORLD_SIZE=$WS
    ibrun -n $WS bash -c "
export RANK=\$SLURM_PROCID
export LOCAL_RANK=\$SLURM_LOCALID
python train.py $@ $COMMON
    "
}

# ============================================================
# STRONG SCALING  (global_batch = 96 = WS × batch_per_rank)
# ============================================================
echo "=== STRONG SCALING ==="

# 1 GPU: batch_per_rank=96 → global=96
launch 1 --batch_size 96 --io_mode sharded

# 3 GPU: batch_per_rank=32 → global=96
launch 3 --batch_size 32 --io_mode sharded

# 6 GPU: batch_per_rank=16 → global=96
launch 6 --batch_size 16 --io_mode sharded

# ============================================================
# WEAK SCALING  (per-rank batch = 16, global grows with WS)
# ============================================================
echo "=== WEAK SCALING ==="

launch 1 --batch_size 16 --io_mode sharded
launch 3 --batch_size 16 --io_mode sharded
launch 6 --batch_size 16 --io_mode sharded

# ============================================================
# IO MODE COMPARISON  (3 GPUs, same workload)
# ============================================================
echo "=== IO MODE: sharded vs broadcast (3 GPUs) ==="

launch 3 --batch_size 16 --io_mode sharded
launch 3 --batch_size 16 --io_mode broadcast

# ============================================================
# OVERLAP COMPARISON  (3 GPUs, sharded)
# ============================================================
echo "=== OVERLAP: baseline vs prefetch (3 GPUs) ==="

launch 3 --batch_size 16 --io_mode sharded
launch 3 --batch_size 16 --io_mode sharded --overlap

echo "=== All scaling experiments done. Results in results/results.csv ==="
