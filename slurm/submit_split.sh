#!/bin/bash
# Submits one run split into parts: a SLURM job array with one element per (task, model),
# each writing to results/<run-name>/parts/task<T>_<model>/, plus a job that merges the parts
# into results/<run-name>/ once every element has ended (the merge lists what it found).
# Every part uses the saved fold file for exactly --tasks (build it first with --build-folds).
# Run from the repository root, e.g.:
#   bash slurm/submit_split.sh --run-name final --tasks "3 6 9" --models "gp gsgp slim svm" --time 24:00:00
#   bash slurm/submit_split.sh --run-name final --tasks "3 6 9" --models "slim" -- --seeds 42 43 --elite-history
# Arguments after -- go to every run_experiment.py call. Submitting the same command again
# resumes unfinished parts (finished runs are skipped).
set -euo pipefail

RUN_NAME=""
TASKS=""
MODELS=""
TIME="24:00:00"
MAX_PARALLEL=8   # the cpu partition is shared; at most this many parts run at once

while [ $# -gt 0 ]; do
    case "$1" in
        --run-name) RUN_NAME=$2; shift 2 ;;
        --tasks) TASKS=$2; shift 2 ;;
        --models) MODELS=$2; shift 2 ;;
        --time) TIME=$2; shift 2 ;;
        --max-parallel) MAX_PARALLEL=$2; shift 2 ;;
        --) shift; break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
if [ -z "$RUN_NAME" ] || [ -z "$TASKS" ] || [ -z "$MODELS" ]; then
    echo "Usage: bash slurm/submit_split.sh --run-name NAME --tasks \"3 6 9\" --models \"gp slim\" [--time HH:MM:SS] [--max-parallel N] [-- run_experiment.py args]" >&2
    exit 1
fi

pairs=()
for task in $TASKS; do
    for model in $MODELS; do
        pairs+=("$task:$model")
    done
done

mkdir -p log
export SPLIT_PAIRS="${pairs[*]}" SPLIT_TASKS="$TASKS" SPLIT_RUN_NAME="$RUN_NAME"
array_id=$(sbatch --parsable --job-name="sld-$RUN_NAME" --time="$TIME" \
    --array="0-$((${#pairs[@]} - 1))%$MAX_PARALLEL" \
    --output="log/%x_%A_%a.out" --error="log/%x_%A_%a.err" \
    slurm/run_experiment.sbatch "$@")
unset SPLIT_PAIRS SPLIT_TASKS SPLIT_RUN_NAME
merge_id=$(sbatch --parsable --job-name="sld-$RUN_NAME-merge" --time=00:30:00 \
    --dependency="afterany:$array_id" \
    slurm/run_experiment.sbatch --run-name "$RUN_NAME" --merge-parts)

echo "Run $RUN_NAME: ${#pairs[@]} parts (${pairs[*]})"
echo "  array job $array_id (logs: log/sld-${RUN_NAME}_${array_id}_<i>.out, <i> = part number above, from 0)"
echo "  merge job $merge_id (runs when all parts have ended; log: log/sld-${RUN_NAME}-merge_${merge_id}.out)"
