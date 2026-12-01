#!/usr/bin/env bash
# Production launcher for ERNIE-5.5-Flash-Preview-HTR v3 on AMD Strix Halo (gfx1151, 128GB).
# Usage:
#   MODE=dspark5  ./serve_ernie55.sh                   # Default: 43L + 3L K=2 DSpark (draft/, num_spec=5)
#   DRAFT_SUBDIR=draft-k3 MODE=dspark5 ./serve_ernie55.sh  # NEW v3 All-K3 DSpark drafter (draft-k3/, 7.39 GiB)
#   MODE=adaptive ./serve_ernie55.sh                   # 43L + 3L DSpark (num_spec=7 + confidence_head adaptive verification)
#   MODE=dspark4  ./serve_ernie55.sh                   # 43L + 3L DSpark (num_spec=4, fastest prose)
#   MODE=dspark7  ./serve_ernie55.sh                   # 43L + 3L DSpark (num_spec=7, peak burst)
#   MODE=target   ./serve_ernie55.sh                   # 43L target-only (batch/long-ctx serving)
#
# Sampling defaults (ERNIE-5.5 v3):
#   Uses Baidu's published generation_config.json defaults (temperature=1.0, top_p=0.95, do_sample=true)
#   natively — NO v1 loop-prevention --override-generation-config override required!
#
# Reasoning & tool-call parsing are enabled by default using the built-in ERNIE-5.5
# parser (both `ernie55` and `ernie5` aliases are registered). Override with
# REASONING_PARSER=none or TOOL_CALL_PARSER=none.
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/hawgauto/vllm-htr:v0.3.0}"
MODEL="${MODEL:-/home/hawg/models/ERNIE-5.5-Flash-Preview-HTR}"
DRAFT_SUBDIR="${DRAFT_SUBDIR:-draft}"
WORKSPACE="${WORKSPACE:-/home/hawg/vllm-htr-ernie55-workspace}"
MODE="${MODE:-dspark5}"
PORT="${PORT:-8000}"
MEM_LIMIT="${MEM_LIMIT:-117g}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
KV_DTYPE="${KV_DTYPE:-nvfp4_ds_mla}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_BATCH="${MAX_BATCH:-2048}"
# 3.75 GiB NVFP4 KV pool -> >1,048,576 KV tokens (1.02x @ 1M) with max-num-seqs=1, mbt=2048, FlashIndexer H=8.
# For 32K FP8/BF16 or smaller CMA hosts, override KV_MEM (e.g. 1395864371) and MAX_MODEL_LEN=32768.
KV_MEM="${KV_MEM:-4026531840}"
GPU_UTIL="${GPU_UTIL:-0.865}"
REASONING_PARSER="${REASONING_PARSER:-ernie55}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-ernie55}"

mkdir -p "${WORKSPACE}/cache" "${WORKSPACE}/tmp"

GROUP_ARGS=(--group-add video)
RENDER_GID="$(getent group render 2>/dev/null | cut -d: -f3 || true)"
if [[ -n "${RENDER_GID}" ]]; then
  GROUP_ARGS+=(--group-add "${RENDER_GID}")
fi

PARSER_ARGS=()
if [[ -n "${REASONING_PARSER}" && "${REASONING_PARSER}" != "none" ]]; then
  PARSER_ARGS+=(--reasoning-parser "${REASONING_PARSER}")
fi
if [[ -n "${TOOL_CALL_PARSER}" && "${TOOL_CALL_PARSER}" != "none" ]]; then
  PARSER_ARGS+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi

SPEC_ARGS=()
MEM_ARGS=(--kv-cache-dtype "${KV_DTYPE}" --kv-cache-memory-bytes "${KV_MEM}")
CG_SIZES=""
case "$MODE" in
  dspark5)
    SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"model\":\"${MODEL}/${DRAFT_SUBDIR}\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\"}")
    CG_SIZES="[1,5,6]"
    ;;
  adaptive)
    SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"model\":\"${MODEL}/${DRAFT_SUBDIR}\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\",\"enable_adaptive_verification\":true}")
    CG_SIZES="[1,2,3,4,5,6,7,8]"
    ;;
  dspark4)
    SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"model\":\"${MODEL}/${DRAFT_SUBDIR}\",\"num_speculative_tokens\":4,\"draft_sample_method\":\"probabilistic\"}")
    CG_SIZES="[1,4,5]"
    ;;
  dspark7)
    SPEC_ARGS=(--speculative-config "{\"method\":\"dspark\",\"model\":\"${MODEL}/${DRAFT_SUBDIR}\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}")
    CG_SIZES="[1,7,8]"
    ;;
  target)
    MAX_NUM_SEQS="${MAX_NUM_SEQS_TARGET:-4}"
    MAX_BATCH="${MAX_BATCH_TARGET:-2048}"
    MEM_ARGS=(--kv-cache-dtype "${KV_DTYPE}" --gpu-memory-utilization "${GPU_UTIL}")
    CG_SIZES="[1,2,4,8]"
    ;;
  *)
    echo "Unknown MODE=$MODE (expected: dspark5 | adaptive | dspark4 | dspark7 | target)" >&2
    exit 1
    ;;
esac

echo "=== Launching ERNIE-5.5-HTR v3 (MODE=${MODE}, DRAFT=${DRAFT_SUBDIR}, IMAGE=${IMAGE}, MEM=${MEM_LIMIT}, PORT=${PORT}) ==="
free -h

exec docker run --rm --name "ernie55_${MODE}" \
  --memory="${MEM_LIMIT}" --memory-swap="${MEM_LIMIT}" \
  --device=/dev/kfd --device=/dev/dri \
  --security-opt seccomp=unconfined "${GROUP_ARGS[@]}" --ipc=host \
  -p "${PORT}:8000" \
  -v "${WORKSPACE}:/workspace" \
  -v "${MODEL}:${MODEL}:ro" \
  -e TMPDIR=/tmp \
  -e ERNIE_HTR_MOE_SPAD3=0 \
  -e ERNIE_TABLE_FREE_ROPE="${ERNIE_TABLE_FREE_ROPE:-1}" \
  -e PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-garbage_collection_threshold:0.6}" \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-128}" \
  -e ERNIE_DSPARK_DRAFT_FILTER="${ERNIE_DSPARK_DRAFT_FILTER:-1}" \
  -e ERNIE_FLASHINDEXER_DECODE="${ERNIE_FLASHINDEXER_DECODE:-1}" \
  "${IMAGE}" \
  "${MODEL}" \
  --trust-remote-code \
  --host 0.0.0.0 --port 8000 \
  --served-model-name ernie-5.5-flash \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens "${MAX_BATCH}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --hf-overrides '{"enable_flashindexer": true}' \
  "${PARSER_ARGS[@]}" \
  "${MEM_ARGS[@]}" \
  -cc.mode=none \
  -cc.cudagraph_capture_sizes="${CG_SIZES}" \
  "${SPEC_ARGS[@]}"
