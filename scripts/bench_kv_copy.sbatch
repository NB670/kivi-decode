#!/bin/bash
#SBATCH -J kv-copy
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH -o logs/%x-%j.out

module purge
module load pytorch/25.10
cd "$SLURM_SUBMIT_DIR"
python benchmarks/bench_batch.py