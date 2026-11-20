#!/bin/bash
#SBATCH -J bench-kivi
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

# Override the GPU like Part 1: sbatch --gres=gpu:l40s:1 -J bench-l40s scripts/bench_kivi.sbatch
# Extra arguments go to bench_kivi.py (for example --skip-triton).
module purge
module load pytorch/25.10
cd "$SLURM_SUBMIT_DIR"
python benchmarks/bench_kivi.py --shape both "$@"
