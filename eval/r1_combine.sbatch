#!/bin/bash
#SBATCH --job-name=jseval_r1comb
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/%u/jseval/logs/r1comb_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/r1comb_%j.out
J=/scratch/$USER/jseval
apptainer exec --env PYTHONNOUSERSITE=1 --env JSEVAL_ROOT=$J \
    --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
    --env JOB_SWARM_REPORTS=$J/scratch_reports --env JOB_SWARM_PROFILE_DIR=$J/profile \
    --bind /scratch/$USER:/scratch/$USER /scratch/$USER/quant_swarm/agent_env.sif \
    python3 $J/harness/combine_r1.py ${1:-llama33}
