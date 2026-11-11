#!/usr/bin/env bash
# Supervised fine-tuning. Multi-turn, <think>-preserving, full fine-tune.
#
#   scripts/train_sft.sh [extra hydra overrides...]
#
# Needs: PVIGIL_DATA_DIR (sft_train.parquet, sft_val.parquet)
#        PVIGIL_BASE_MODEL, PVIGIL_CKPT_DIR
# Optional: PVIGIL_NPROC (default: all visible GPUs), PVIGIL_SFT_CONFIG
. "$(dirname "$0")/_common.sh"
require PVIGIL_DATA_DIR PVIGIL_BASE_MODEL PVIGIL_CKPT_DIR

CONFIG="${PVIGIL_SFT_CONFIG:-qwen3_8b}"
NPROC="${PVIGIL_NPROC:-$(python3 -c 'import torch;print(torch.cuda.device_count())')}"

for f in sft_train.parquet sft_val.parquet; do
    [ -f "${PVIGIL_DATA_DIR}/${f}" ] || {
        echo "[pvigil] missing ${PVIGIL_DATA_DIR}/${f} — run scripts/prepare_data.sh sft" >&2
        exit 4; }
done

echo "[pvigil] SFT  config=${CONFIG}  gpus=${NPROC}  base=${PVIGIL_BASE_MODEL}"
exec torchrun --standalone --nproc_per_node="${NPROC}" \
    -m verl.trainer.fsdp_sft_trainer \
    --config-path "${PVIGIL_ROOT}/configs/sft" \
    --config-name "${CONFIG}" \
    "$@"
