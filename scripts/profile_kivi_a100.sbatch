#!/bin/bash
#SBATCH -J ncu-kivi-a100
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out

module purge
module load pytorch/25.10
module load cuda/13.0.1
cd "$SLURM_SUBMIT_DIR"

apptainer exec --nv --bind "$CUDA_HOME" "$PYTORCH_25_10_SIF" \
  "$CUDA_HOME/bin/ncu" --profile-from-start off \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  python benchmarks/profile_kivi.py