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

# Other GPUs: sbatch --gres=gpu:l40s:1 -J ncu-kivi-l40s scripts/profile_kivi_a100.sbatch
# Warm-up calls run before profiler.start(), so Triton autotuning is not profiled.
source scripts/env.sh
module load cuda/13.0.1

apptainer exec --nv --bind "$CUDA_HOME" "$PYTORCH_25_10_SIF" \
  "$CUDA_HOME/bin/ncu" --profile-from-start off \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section WarpStateStats \
  --section Occupancy \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
  python benchmarks/profile_kivi.py
