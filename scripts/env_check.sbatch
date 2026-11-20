#!/bin/bash
#SBATCH -J env-check
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:10:00
#SBATCH -o logs/%x-%j.out

source scripts/env.sh
apptainer exec --nv "$PYTORCH_25_10_SIF" sh -c "ls /.singularity.d/libs | grep libcuda" 2>&1 | head -3
python tools/env_check.py
