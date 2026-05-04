#!/bin/bash
# scripts/setup_env_ls6.sh
# Run once on a Lonestar6 login node to build the Python environment.
set -e

module purge
module load python3/3.9.7

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas matplotlib mpi4py

echo "[setup] Building OpenMP extension..."
python setup_omp.py build_ext --inplace

echo "[setup] Done.  Activate with: source .venv/bin/activate"
