#!/bin/bash
#SBATCH --job-name=jseval_r1judge
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:A100:2
#SBATCH --exclude=b8-1,b8-2,b8-3,ra4-1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/jseval/logs/r1judge_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/r1judge_%j.out
# Listwise re-rank eval. Starts vLLM exactly like nightly_analyze.sbatch
# (same container, env, binds, TP=2, per-model flags), then runs
# eval_rerank.py (agent_env.sif, same as the nightly DAG) against it.
#   sbatch rerank_eval.sbatch [MODEL_PATH] [eval_rerank.py args...]
#   sbatch --export=ALL,PERSONAS="prod resume" rerank_eval.sbatch /data/models/llama-3.3-70b-instruct-awq --tag llama33
# MODEL_PATH is as seen INSIDE the container (/data = /scratch/$USER/data).
# GPU override at submit time, e.g. --gres=gpu:L40S:2 --exclude= (see HARNESS.md).
set -uo pipefail
J=/scratch/$USER/jseval
source $J/harness/window_guard.sh 60
mkdir $J/results/.r1judge_lock 2>/dev/null || { echo "another r1judge job already ran - exiting"; exit 0; }
MODEL_PATH=${1:-/data/models/llama-3.3-70b-instruct-awq}
shift || true

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
case "$GPU_NAME" in
    *A100*) TORCH_ARCH="8.0";  FP8_OK=0 ;;
    *L40S*) TORCH_ARCH="8.9";  FP8_OK=1 ;;
    *B200*) TORCH_ARCH="10.0"; FP8_OK=1 ;;
    *)      TORCH_ARCH="9.0";  FP8_OK=1 ;;
esac
echo "GPU: $GPU_NAME (arch $TORCH_ARCH) model: $MODEL_PATH"

# Per-model flags - copied from nightly_analyze.sbatch's ladder.
VLLM_SIF=/scratch/$USER/quant_swarm/vllm_inference.sif
VLLM_V1_ENV="--env VLLM_USE_V1=0"
case "$MODEL_PATH" in
    *qwen3-next*)
        [ "$FP8_OK" = "1" ] || { echo "FP8 model needs H100/B200/L40S - aborting"; exit 2; }
        [ -f /scratch/$USER/quant_swarm/vllm2_inference.sif ] && VLLM_SIF=/scratch/$USER/quant_swarm/vllm2_inference.sif
        VLLM_EXTRA_ARGS="--max-model-len 32768 --gdn-prefill-backend triton --gpu-memory-utilization 0.70"
        VLLM_V1_ENV="" ;;
    *awq*)
        VLLM_EXTRA_ARGS="--quantization awq --dtype float16 --gpu-memory-utilization 0.70" ;;
    *)
        VLLM_EXTRA_ARGS="--dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 32768"
        [ -f /scratch/$USER/quant_swarm/vllm2_inference.sif ] && VLLM_SIF=/scratch/$USER/quant_swarm/vllm2_inference.sif
        VLLM_V1_ENV="" ;;
esac
# Smaller cards (L40S 48GB): 0.70 util leaves ~9GB KV, not enough for the
# 128k default context (job 48674377). No embedder co-tenant in the eval, so
# raise util and cap context - re-rank prompts are ~4k tokens, output-neutral.
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${GPU_MEM:-0}" -lt 70000 ]; then
    VLLM_EXTRA_ARGS="$(echo $VLLM_EXTRA_ARGS | sed -e 's/--gpu-memory-utilization [0-9.]*/--gpu-memory-utilization 0.92/' -e 's/--max-model-len [0-9]*//') --max-model-len 16384"
fi
# Random port: sibling eval jobs may share the node.
PORT=$(shuf -i 18000-18999 -n 1)
echo "vLLM: $VLLM_SIF $VLLM_EXTRA_ARGS port $PORT"

export SLURM_STEP_RESV_PORTS=1
export SLURM_OVERLAP=1
apptainer exec --nv --ipc \
    $VLLM_V1_ENV \
    --env http_proxy="" --env https_proxy="" --env all_proxy="" \
    --env TORCH_CUDA_ARCH_LIST="$TORCH_ARCH" \
    --env NVIDIA_REQUIRE_CUDA="cuda>=12.0" \
    --bind /scratch/$USER/data:/data:ro \
    "$VLLM_SIF" \
    python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size 2 \
    --port $PORT \
    $VLLM_EXTRA_ARGS > $J/logs/r1judge_vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM on $PORT..."
while ! timeout 1 bash -c "echo > /dev/tcp/localhost/$PORT" 2>/dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "CRITICAL: vLLM crashed during startup:"; tail -40 $J/logs/r1judge_vllm_${SLURM_JOB_ID}.log
        exit 1
    fi
    sleep 5
done
# port bound != model ready: wait for /v1/models
for i in $(seq 1 120); do
    curl -s localhost:$PORT/v1/models | grep -q '"id"' && break; sleep 5
done
echo "vLLM ready after ${SECONDS}s"

RC=0
for P in ${PERSONAS:-prod}; do
    apptainer exec --nv \
        --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
        --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
        --env JOB_SWARM_REPORTS=$J/scratch_reports \
        --bind /scratch/$USER:/scratch/$USER \
        /scratch/$USER/quant_swarm/agent_env.sif \
        python3 $J/harness/eval_judge.py --url http://localhost:$PORT/v1/chat/completions \
            --model "$MODEL_PATH" --persona $P "$@" || RC=$?
done
nvidia-smi --query-gpu=memory.used --format=csv,noheader
kill $VLLM_PID 2>/dev/null || true
sleep 5; pkill -u $USER -f "api_server.*--port $PORT" 2>/dev/null || true
exit $RC
