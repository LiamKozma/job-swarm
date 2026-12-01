#!/bin/bash
#SBATCH --job-name=jseval_rerank
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:A100:2
#SBATCH --exclude=b8-1,b8-2,b8-3,ra4-1
#SBATCH --time=01:45:00
#SBATCH --output=/scratch/%u/jseval/logs/rerank_%j.out
#SBATCH --error=/scratch/%u/jseval/logs/rerank_%j.out
# Listwise re-rank eval. Starts vLLM exactly like nightly_analyze.sbatch
# (same container, env, binds, TP=2, per-model flags), then runs
# eval_rerank.py (agent_env.sif, same as the nightly DAG) against it.
#   sbatch rerank_eval.sbatch [MODEL_PATH] [eval_rerank.py args...]
#   sbatch --export=ALL,PERSONAS="prod resume" rerank_eval.sbatch /data/models/llama-3.3-70b-instruct-awq --tag llama33
# MODEL_PATH is as seen INSIDE the container (/data = /scratch/$USER/data).
# GPU override at submit time, e.g. --gres=gpu:L40S:2 --exclude= (see HARNESS.md).
set -uo pipefail
J=/scratch/$USER/jseval
source $J/harness/window_guard.sh ${GUARD_MIN:-105}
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
CHAT_KW=""
case "$MODEL_PATH" in
    *qwen3-next*)
        [ "$FP8_OK" = "1" ] || { echo "FP8 model needs H100/B200/L40S - aborting"; exit 2; }
        [ -f /scratch/$USER/quant_swarm/vllm2_inference.sif ] && VLLM_SIF=/scratch/$USER/quant_swarm/vllm2_inference.sif
        VLLM_EXTRA_ARGS="--max-model-len 32768 --gdn-prefill-backend triton --gpu-memory-utilization 0.70"
        VLLM_V1_ENV="" ;;
    *awq*)
        # AWQ_KERNEL=awq (production today) | awq_marlin (llm_patch)
        VLLM_EXTRA_ARGS="--quantization ${AWQ_KERNEL:-awq} --dtype float16 --gpu-memory-utilization 0.70" ;;
    /jmodels/qwen3.8*)
        # bake-off 09-30: Qwen3.8-27B (BF16 on A100, -fp8 on H100/L40S), vLLM 0.22.1, thinking OFF server-side
        VLLM_SIF=/scratch/$USER/quant_swarm/vllm_inference.sif
        VLLM_EXTRA_ARGS="--language-model-only --reasoning-parser qwen3 --max-model-len 32768 --gpu-memory-utilization 0.85"
        CHAT_KW='{"enable_thinking": false}'
        VLLM_V1_ENV="" ;;
    /jmodels/gemma-4*)
        VLLM_SIF=/scratch/$USER/quant_swarm/vllm_inference.sif
        VLLM_EXTRA_ARGS="--language-model-only --max-model-len 32768 --gpu-memory-utilization 0.85"
        CHAT_KW='{"enable_thinking": false}'
        VLLM_V1_ENV="" ;;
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
echo "vLLM: $VLLM_SIF $VLLM_EXTRA_ARGS ${EXTRA_VLLM:-} chat_kw=$CHAT_KW port $PORT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; hostname

export SLURM_STEP_RESV_PORTS=1
export SLURM_OVERLAP=1
apptainer exec --nv --ipc \
    $VLLM_V1_ENV \
    --env http_proxy="" --env https_proxy="" --env all_proxy="" \
    --env TORCH_CUDA_ARCH_LIST="$TORCH_ARCH" \
    --env NVIDIA_REQUIRE_CUDA="cuda>=12.0" \
    --bind /scratch/$USER/data:/data:ro \
    --bind /scratch/$USER/jseval/models:/jmodels:ro \
    "$VLLM_SIF" \
    python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size ${TP:-2} \
    --port $PORT \
    $VLLM_EXTRA_ARGS ${EXTRA_VLLM:-} ${CHAT_KW:+--default-chat-template-kwargs "$CHAT_KW"} > $J/logs/rerank_vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!

echo "Waiting for vLLM on $PORT..."
while ! timeout 1 bash -c "echo > /dev/tcp/localhost/$PORT" 2>/dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "CRITICAL: vLLM crashed during startup:"; tail -40 $J/logs/rerank_vllm_${SLURM_JOB_ID}.log
        exit 1
    fi
    sleep 5
done
# port bound != model ready: wait for /v1/models
for i in $(seq 1 120); do
    curl -s localhost:$PORT/v1/models | grep -q '"id"' && break; sleep 5
done
echo "vLLM ready after ${SECONDS}s"

# One vLLM start, several passes: PERSONAS="prod resume" (sbatch --export=ALL,PERSONAS=...)
RC=0
# Round 2: PASSES="args A|args B" = several prod-persona passes with different eval_rerank args.
if [ -n "${PASSES:-}" ]; then
    IFS='|' read -ra PSS <<< "$PASSES"
    for X in "${PSS[@]}"; do
        apptainer exec --nv \
            --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
            --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
            --env JOB_SWARM_REPORTS=$J/scratch_reports \
            --bind /scratch/$USER:/scratch/$USER \
            /scratch/$USER/quant_swarm/agent_env.sif \
            python3 $J/harness/eval_rerank.py --url http://localhost:$PORT/v1/chat/completions \
                --model "$MODEL_PATH" --persona prod $X || RC=$?
    done
    PERSONAS=""
fi
for P in ${PERSONAS-prod}; do
    apptainer exec --nv \
        --env PYTHONNOUSERSITE=1 --env PYTHONUNBUFFERED=1 --env JSEVAL_ROOT=$J \
        --env JOB_SWARM_DB=$J/db/job_swarm.snap.db --env JOB_SWARM_DATA=$J/scratch_data \
        --env JOB_SWARM_REPORTS=$J/scratch_reports \
        --bind /scratch/$USER:/scratch/$USER \
        /scratch/$USER/quant_swarm/agent_env.sif \
        python3 $J/harness/eval_rerank.py --url http://localhost:$PORT/v1/chat/completions \
            --model "$MODEL_PATH" --persona $P "$@" || RC=$?
done
kill $VLLM_PID 2>/dev/null || true
sleep 5; pkill -u $USER -f "api_server.*--port $PORT" 2>/dev/null || true
exit $RC
