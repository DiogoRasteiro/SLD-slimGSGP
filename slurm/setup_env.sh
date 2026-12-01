#!/bin/bash
# One-time setup on a SLURM server with a shared Anaconda install.
# Run from the repository root:  bash slurm/setup_env.sh
# Creates ./conda-env (Python 3.12, CPU-only torch) with slim_v2 and this project installed editable.
# The dataset is not in git: copy data/{1,2,3}year/ here separately.
set -euo pipefail

SLIM_V2_COMMIT=ae26480a213aa66c4cc56e1ba15bea1e3011c10f   # slim_v2 version the pipeline was tested with

if [ ! -d slim_v2 ]; then
    git clone https://github.com/Narden91/slim_v2.git
fi
git -C slim_v2 checkout "$SLIM_V2_COMMIT"

source /usr/local/anaconda3/etc/profile.d/conda.sh
if [ ! -d conda-env ]; then
    conda create --prefix ./conda-env python=3.12 -y
fi
conda activate ./conda-env

# CPU wheel first, so installing slim_v2 doesn't pull the multi-GB CUDA build.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ./slim_v2
pip install -e ".[dev]"
pip freeze > requirements-tested.txt
# run_experiment.sbatch writes its job logs here; SLURM won't create the folder itself.
mkdir -p log
echo "Environment ready: conda activate ./conda-env"
