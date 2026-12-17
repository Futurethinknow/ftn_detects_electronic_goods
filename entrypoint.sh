#!/bin/bash
# Container entrypoint for the ftn_detects_electronic_goods worker.
#
#   default                             → continuous worker against detections.electronic_goods_work_queue
#   ELECTRONIC_GOODS_POPULATE_QUEUE_ON_START=true → enqueue first # missing data
#   any arguments                       → passed straight to the ftn_detects_electronic_goods CLI
set -euo pipefail

export WORKER_NAME="${WORKER_NAME:-od2-$(hostname)}"
export ELECTRONIC_GOODS_WORKER_BATCH_SIZE="${ELECTRONIC_GOODS_WORKER_BATCH_SIZE:-8}"
export ELECTRONIC_GOODS_PIPELINE_VERSION="${ELECTRONIC_GOODS_PIPELINE_VERSION:-qwen-electronic-goods-v1}"
export ELECTRONIC_GOODS_OUTPUT_DIR="${ELECTRONIC_GOODS_OUTPUT_DIR:-/work/output}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-us-east-2}}"
export HF_HOME="${HF_HOME:-/opt/hf_cache}"
# Reduce CUDA allocator fragmentation; memory is shared with the host on unified-memory GPUs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ELECTRONIC_GOODS_SAM3_REPO="${ELECTRONIC_GOODS_SAM3_REPO:-/opt/sam3}"
export ELECTRONIC_GOODS_SAM3_CHECKPOINT="${ELECTRONIC_GOODS_SAM3_CHECKPOINT:-/opt/models/sam3/sam3.pt}"
mkdir -p "$ELECTRONIC_GOODS_OUTPUT_DIR" "$HF_HOME"

if [ "$#" -gt 0 ]; then
    exec ftn_detects_electronic_goods "$@"
fi

echo "[entrypoint] ftn_detects_electronic_goods worker"
echo "[entrypoint] WORKER_NAME=$WORKER_NAME"
echo "[entrypoint] ELECTRONIC_GOODS_WORKER_BATCH_SIZE=$ELECTRONIC_GOODS_WORKER_BATCH_SIZE"
echo "[entrypoint] ELECTRONIC_GOODS_PIPELINE_VERSION=$ELECTRONIC_GOODS_PIPELINE_VERSION"
echo "[entrypoint] ELECTRONIC_GOODS_SAM3_CHECKPOINT=$ELECTRONIC_GOODS_SAM3_CHECKPOINT"

if [ "${ELECTRONIC_GOODS_POPULATE_QUEUE_ON_START:-false}" = "true" ]; then
    args=(--mode queue)
    [ -n "${QUEUE_LIMIT:-}" ]    && args+=(--limit "$QUEUE_LIMIT")
    echo "[entrypoint] Populating queue: ${args[*]}"
    ftn_detects_electronic_goods "${args[@]}"
fi

exec ftn_detects_electronic_goods --mode worker \
    --worker-name "$WORKER_NAME" \
    --batch-size "$ELECTRONIC_GOODS_WORKER_BATCH_SIZE" \
    --continuous
