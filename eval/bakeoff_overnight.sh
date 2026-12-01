#!/bin/bash
# Reranker bake-off (09-30). Submits eval-only jobs that START after the nightly window
# (--begin 01:35 ET) and can never run into the next one (--deadline 21:30 ET).
# <=2 GPUs, <=2h, --ntasks=1 each. Usage: bash bakeoff_overnight.sh [begin] [tier-set]
set -euo pipefail
cd /scratch/lmk04992/jseval/harness
BEGIN=${1:-"$(TZ=America/New_York date -d 'tomorrow 01:35' +%Y-%m-%dT%H:%M:%S)"}
[ "$(TZ=America/New_York date +%H)" -lt 12 ] && BEGIN=${1:-"$(TZ=America/New_York date -d 'today 01:35' +%Y-%m-%dT%H:%M:%S)"}
DL="$(TZ=America/New_York date -d "$(echo $BEGIN | cut -dT -f1) 21:30" +%Y-%m-%dT%H:%M:%S)"
P=/scratch/lmk04992/jseval/harness/prompts
A100="--gres=gpu:A100:2 --exclude=b7-3,b8-1,b8-2,b8-3,ra4-1"
H100="--gres=gpu:H100:2 --exclude=ra5-1,ra5-3,ra5-4,ra7-1,ra7-3,ra7-4,ra8-1,ra8-2,b7-3"
# standard pass set (same seed-7 lists as every earlier run; seed 8 doubles n)
STD="--concurrency 16 --tag T_prod"
STD+="|--concurrency 16 --seed 8 --tag T_prod_s8"
STD+="|--concurrency 16 --order-from V0_prodscore --tag T_prod_ps"
STD+="|--concurrency 16 --prompt-file $P/rubric_list.txt --tag T_rubric"
STD+="|--concurrency 16 --seed 8 --prompt-file $P/rubric_list.txt --tag T_rubric_s8"
STD+="|--concurrency 16 --order-from V0_prodscore --prompt-file $P/rubric_list.txt --tag T_rubric_ps"
STD+="|--concurrency 32 --mode pointwise --prompt-file $P/rubric_point.txt --tag T_point"
STD+="|--concurrency 32 --seed 8 --mode pointwise --prompt-file $P/rubric_point.txt --tag T_point_s8"
STD+="|--concurrency 16 --structured --tag T_prod_so"
STD+="|--lists 2 --tag T_serial"                      # production-like single-stream latency
sub() {  # name gres model tag-prefix [env]
  local name=$1 gres=$2 model=$3 tp=$4 env=${5:-}
  sbatch --begin="$BEGIN" --deadline="$DL" -J "$name" $gres --time=01:50:00 \
    --export=ALL,GUARD_MIN=110${env:+,$env},PASSES="${STD//T_/${tp}_}" rerank_eval.sbatch "$model"
}
sub rr_llama_awq   "$A100" /data/models/llama-3.3-70b-instruct-awq   bo_llama_a100    AWQ_KERNEL=awq
sub rr_q38_bf16    "$A100" /jmodels/qwen3.8-27b                      bo_q38_a100
sub rr_qnext_fp8   "$H100" /data/models/qwen3-next-80b-a3b-instruct-fp8 bo_qnext_h100
sub rr_gemma4      "$A100" /jmodels/gemma-4-31b-it                   bo_gemma4_a100
# kernel-only speed check (same model, awq_marlin), short
sbatch --begin="$BEGIN" --deadline="$DL" -J rr_llama_marlin $A100 --time=00:50:00 \
  --export=ALL,GUARD_MIN=50,AWQ_KERNEL=awq_marlin,PASSES="--concurrency 16 --tag bo_llamamarlin_a100_prod|--lists 2 --tag bo_llamamarlin_a100_serial" \
  rerank_eval.sbatch /data/models/llama-3.3-70b-instruct-awq
squeue -u lmk04992 -o "%i %j %T %S %b %R" | grep rr_
