#!/bin/bash
# Runs run_experiment.py as a SLURM batch job; all arguments are passed through.
# Submit from the repository root, e.g.:
#   sbatch slurm/run_experiment.sbatch --task 3 6 9 --timing
#   sbatch --time=72:00:00 slurm/run_experiment.sbatch --task 3 6 9
# Options given to sbatch on the command line override the defaults below.
# Runs resume, so a job stopped by its time limit can simply be resubmitted.
# Don't run two jobs into the same results folder at once (use --run-name).
#SBATCH --job-name=sld-cv
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err
set -euo pipefail

source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate ./conda-env

# Keep torch/BLAS within the cores the job was given.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONIOENCODING=utf-8

srun python run_experiment.py "$@"
