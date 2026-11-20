#!/bin/bash
#SBATCH -J ppl
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-a100|gpu-a40|gpu-l40s|gpu-h100|gpu-h200
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

# Usage: sbatch -J ppl-b2-r128 scripts/ppl.sbatch --bits 2 --residual 128
# Accuracy only, so any sm80+ GPU works (the container PyTorch needs sm75+; V100 fails).
# Model and dataset are read from the Hugging Face cache in ~/scratch/hf.
source scripts/env.sh
export HF_HOME="$HOME/scratch/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python eval/ppl.py "$@"
