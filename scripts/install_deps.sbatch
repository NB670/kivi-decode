#!/bin/bash
#SBATCH -J install-deps
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out

# One-time: install the accuracy-check packages into $PYTHONUSERBASE for the container's python.
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
python -m pip install --user "transformers==5.23.0" datasets
python -c "import transformers, datasets; print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
