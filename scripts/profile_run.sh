#!/bin/bash
#SBATCH -J tinygpt_profile
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 3
#SBATCH -t 00:20:00
#SBATCH -A <your_allocation>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Profile a representative 3-GPU run.
# Uses PyTorch profiler (built-in, no extra install).
# Optional: wrap python with hpcrun if HPCToolkit is available.

mkdir -p logs results profiler_output
source .venv/bin/activate

export OMP_NUM_THREADS=8
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29501
export WORLD_SIZE=3

ibrun bash -c '
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID

# PyTorch profiler — only rank 0 writes traces to avoid collisions
if [ "$RANK" = "0" ]; then
    python - <<EOF
import torch
from torch.profiler import profile, record_function, ProfilerActivity
import sys, os
sys.path.insert(0, ".")
from train import parse_args, run

args = parse_args()
args.max_steps = 10
args.batch_size = 16
args.seq_len = 128
args.use_omp_preprocess = True

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("profiler_output"),
) as prof:
    run(args)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
EOF
else
    python train.py \
        --max_steps 10 \
        --batch_size 16 \
        --seq_len 128 \
        --use_omp_preprocess
fi
'

echo "[profile] Done. Trace in profiler_output/. View with TensorBoard:"
echo "  tensorboard --logdir=profiler_output"
