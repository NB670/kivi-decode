# Shared setup for Part 2 jobs. Source it after the #SBATCH header.
module purge
module load pytorch/25.10
# Apptainer binds the host driver into /.singularity.d/libs, which Triton's libcuda lookup does not search.
export TRITON_LIBCUDA_PATH=/.singularity.d/libs
# Extra packages (transformers, datasets) are installed with pip --user into scratch, not the home quota.
export PYTHONUSERBASE="$HOME/scratch/pyuser"
cd "$SLURM_SUBMIT_DIR"
