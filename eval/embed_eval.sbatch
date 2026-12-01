#!/bin/bash
#SBATCH --job-name=jseval_embed
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:A100:1
#SBATCH --exclude=b8-1,b8-2,b8-3,ra4-1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/jseval/logs/embed_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/embed_%j.out
# Embedding FIT eval. Usage:
#   sbatch embed_eval.sbatch V0,V0_stored,V0_pooled
#   sbatch embed_eval.sbatch MYTRY '{"base":"V0","max_seq":2048}'
# Same container as the nightly DAG (agent_env.sif), models from the HF
# cache in $HOME (offline). The A100 --exclude list is the nightly's
# known-bad-driver list (job_swarm_nightly.sh).
set -uo pipefail
J=/scratch/$USER/jseval
source $J/harness/window_guard.sh 60
VARIANT=${1:-V0}
SPEC=${2:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ARGS=(--variant "$VARIANT")
[ -n "$SPEC" ] && ARGS+=(--spec "$SPEC")
apptainer exec --nv \
    --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
    --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
    --env JOB_SWARM_REPORTS=$J/scratch_reports --env JOB_SWARM_PROFILE_DIR=$J/profile \
    --bind $HOME:$HOME --bind /scratch/$USER:/scratch/$USER \
    /scratch/$USER/quant_swarm/agent_env.sif \
    python3 $J/harness/eval_embed.py "${ARGS[@]}"
