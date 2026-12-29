#!/usr/bin/env bash
# Single-image demo for AsymPipe + Qwen-Image-Edit.
# Required environment variables:
#   QWEN_MODEL_PATH=<path to Qwen-Image-Edit-2511 weights>
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/.." && pwd)"
cd "$REPO_ROOT"

NUM_GPUS=${NUM_GPUS:-8}
MODEL_ID=${QWEN_MODEL_PATH:?"please export QWEN_MODEL_PATH=<path to Qwen-Image-Edit-2511>"}
TEST_IMG=${TEST_IMG:-"$REPO_ROOT/test_data/demo.jpg"}
PROMPT=${PROMPT:-"Turn the dog white."}
NEG_PROMPT=${NEG_PROMPT:- }
SAVE_PATH=${SAVE_PATH:-"$REPO_ROOT/outputs/single_image/asympipe_qwen.png"}
SEED=${SEED:-42}
MASTER_PORT=${MASTER_PORT:-29500}
DETECT_MASK_OUT=${DETECT_MASK_OUT:-}

mkdir -p "$(dirname "$SAVE_PATH")"

ARGS=(
    --model-id "$MODEL_ID"
    --image "$TEST_IMG"
    --prompt "$PROMPT"
    --save "$SAVE_PATH"
    --seed "$SEED"
)

if [[ -n "$DETECT_MASK_OUT" && "$DETECT_MASK_OUT" != "0" ]]; then
    mkdir -p "$(dirname "$DETECT_MASK_OUT")"
    ARGS+=(--detect-save "$DETECT_MASK_OUT")
fi
[[ -n "$NEG_PROMPT" ]] && ARGS+=(--negative-prompt "$NEG_PROMPT")

echo "NUM_GPUS = $NUM_GPUS"
echo "MODEL    = $MODEL_ID"
echo "IMAGE    = $TEST_IMG"
echo "PROMPT   = $PROMPT"
echo "SAVE     = $SAVE_PATH"

torchrun --nproc_per_node="$NUM_GPUS" --master_port="$MASTER_PORT" \
    scripts/run_asympipe_qwen.py "${ARGS[@]}" "$@"
