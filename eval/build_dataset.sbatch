#!/bin/bash
#SBATCH --job-name=jseval_build
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/jseval/logs/build_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/build_%j.out
# Packs data/dataset.jsonl from the SNAPSHOT DB (jseval/db/job_swarm.snap.db).
# Re-snapshot first if you want fresh background (see HARNESS.md).
set -uo pipefail
J=/scratch/$USER/jseval
source $J/harness/window_guard.sh 30
apptainer exec \
    --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
    --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
    --env JOB_SWARM_REPORTS=$J/scratch_reports --env JOB_SWARM_PROFILE_DIR=$J/profile \
    --bind /scratch/$USER:/scratch/$USER \
    /scratch/$USER/quant_swarm/agent_env.sif \
    python3 $J/harness/build_dataset.py --db $J/db/job_swarm.snap.db "$@"
