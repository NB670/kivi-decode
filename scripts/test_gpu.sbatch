#!/bin/bash
#SBATCH -J test-gpu
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

# Runs pytest inside the PyTorch container. Extra arguments go to pytest.
# The cpu variant has no GPU, so Triton kernels run through TRITON_INTERPRET=1 (see tests/conftest.py).
module purge
module load pytorch/25.10
cd "$SLURM_SUBMIT_DIR"
python -m pytest -v "$@"
