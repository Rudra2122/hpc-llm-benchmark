"""
run_experiments.py
==================
Local experiment driver for Mac/CPU smoke-tests and single-node runs.
For real HPC experiments, use the SLURM scripts in scripts/.

Experiments driven here:
  1. Baseline single-process
  2. Overlap vs no-overlap comparison
  3. OMP thread sensitivity (if omp_preprocess built)
  4. IO mode comparison (sharded vs broadcast) — single node only

Strong and weak scaling experiments require ibrun on Lonestar6;
see scripts/run_scaling.sh.
"""

import subprocess
import sys
import os


BASE_CMD = [
    "python", "train.py",
    "--max_steps", "20",
    "--batch_size", "16",
    "--seq_len", "128",
    "--seed", "1234",
    "--log_interval", "5",
]


def run(extra, label):
    cmd = BASE_CMD + extra
    print(f"\n{'='*60}")
    print(f"[exp] {label}")
    print(f"[exp] cmd: {' '.join(cmd)}")
    print('='*60)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"[exp] FAILED: {label}")


# ---- 1. Baseline (no OMP, no overlap, sharded) ----
run([], "baseline — no overlap, sharded IO")

# ---- 2. OMP preprocessing ----
run(["--use_omp_preprocess"], "OMP preprocessing enabled")

# ---- 3. Overlap (producer-consumer) ----
run(["--use_omp_preprocess", "--overlap"], "OMP + overlap (producer-consumer)")

# ---- 4. IO mode: broadcast vs sharded (single process — trivial here) ----
run(["--io_mode", "broadcast"], "IO mode: broadcast (single proc — no diff)")
run(["--io_mode", "sharded"],   "IO mode: sharded (single proc — default)")

print("\n[exp] All local experiments done.  Check results/results.csv")
print("[exp] For scaling experiments run: sbatch scripts/run_scaling.sh")
