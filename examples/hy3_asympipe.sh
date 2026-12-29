#!/bin/bash
# Single-image demo for AsymPipe + HunyuanImage-3.
# Required environment variables:
#   HY_MODEL_PATH=<path to HunyuanImage-3-Instruct weights>
set -euo pipefail
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
export VAE_TILING="${VAE_TILING:-0}"

NUM_GPUS=${NUM_GPUS:-8}
MODEL_PATH=${HY_MODEL_PATH:?"please export HY_MODEL_PATH=<path to HunyuanImage-3-Instruct>"}
TEST_IMG=${TEST_IMG:-"$REPO_ROOT/test_data/demo.jpg"}
PROMPT=${PROMPT:-"Turn the dog white."}
SAVE_PATH=${SAVE_PATH:-"$REPO_ROOT/outputs/single_image/asympipe_hy3.png"}
SEED=${SEED:-42}
MASTER_PORT=${MASTER_PORT:-29500}
DETECT_MASK_OUT="${DETECT_MASK_OUT:-}"
mkdir -p "$(dirname "$SAVE_PATH")"

EXTRA_ARGS=()
if [[ -n "$DETECT_MASK_OUT" && "$DETECT_MASK_OUT" != "0" ]]; then
    mkdir -p "$(dirname "$DETECT_MASK_OUT")"
    EXTRA_ARGS+=(--detect-mask-out "$DETECT_MASK_OUT")
fi

echo "NUM_GPUS = $NUM_GPUS"
echo "MODEL    = $MODEL_PATH"
echo "IMAGE    = $TEST_IMG"
echo "PROMPT   = $PROMPT"
echo "SAVE     = $SAVE_PATH"

torchrun --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
    scripts/run_asympipe_hunyuan.py \
    --model-id "$MODEL_PATH" \
    --image "$TEST_IMG" \
    --prompt "$PROMPT" \
    --save "$SAVE_PATH" \
    --seed "$SEED" \
    "${EXTRA_ARGS[@]}" "$@"
