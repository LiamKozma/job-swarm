#!/bin/bash
#SBATCH --job-name=jseval_r1pt
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:L40S:1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/jseval/logs/r1patch_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/r1patch_%j.out
# Round-1 embedding variants + Qwen3-Reranker-4B (eval_r1.py). May be submitted
# twice with different --gres (first to start wins; the other exits on the lock).
set -uo pipefail
J=/scratch/$USER/jseval
source $J/harness/window_guard.sh 30
mkdir $J/results/.r1patch_lock 2>/dev/null || { echo "another r1emb job already ran - exiting"; exit 0; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv \
    --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
    --env JOB_SWARM_EMBED_MODEL=Qwen/Qwen3-Embedding-8B --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
    --env JOB_SWARM_REPORTS=$J/scratch_reports --env JOB_SWARM_PROFILE_DIR=$J/profile \
    --bind $HOME:$HOME --bind /scratch/$USER:/scratch/$USER \
    /scratch/$USER/quant_swarm/agent_env.sif \
    python3 $J/harness/test_patch_r1.py
