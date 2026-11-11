#!/usr/bin/env bash
# GRPO over the agent loop. Every rollout is a real multi-turn episode against a
# live PVAtlas, so the retrieval service must be up before this starts.
#
#   scripts/train_rl.sh [extra hydra overrides...]
#
# Needs: PVIGIL_DATA_DIR (rl_train.parquet, rl_val.parquet)
#        PVIGIL_SFT_CKPT, PVIGIL_CKPT_DIR, PVATLAS_BASE_URL
# Optional: PVIGIL_RL_CONFIG (default grpo), PVIGIL_AGENT_REWARD_MODULE,
#           PVIGIL_JUDGE_ENABLE / PVIGIL_JUDGE_CREDS_FILE (the reward's LLM judge)
. "$(dirname "$0")/_common.sh"
require PVIGIL_DATA_DIR PVIGIL_SFT_CKPT PVIGIL_CKPT_DIR PVATLAS_BASE_URL
atlas_up

CONFIG="${PVIGIL_RL_CONFIG:-grpo}"
NGPU="${PVIGIL_NPROC:-$(python3 -c 'import torch;print(torch.cuda.device_count())')}"

for f in rl_train.parquet rl_val.parquet; do
    [ -f "${PVIGIL_DATA_DIR}/${f}" ] || {
        echo "[pvigil] missing ${PVIGIL_DATA_DIR}/${f} — run scripts/prepare_data.sh rl" >&2
        exit 4; }
done

if ! ray status >/dev/null 2>&1; then
    echo "[pvigil] starting a local ray head on ${NGPU} GPUs"
    ray start --head --num-gpus="${NGPU}" >/dev/null
fi

# The reward is computed in the rollout worker, not through verl's
# custom_reward_function. The loop prints which module is active; grep for it
# before believing a reward change took effect. See reward/verl_hook.py.
echo "[pvigil] RL  config=${CONFIG}  gpus=${NGPU}  init=${PVIGIL_SFT_CKPT}"
echo "[pvigil] reward module = ${PVIGIL_AGENT_REWARD_MODULE:-pvigil.reward.reward}"
exec python3 -m verl.trainer.main_ppo \
    --config-path "${PVIGIL_ROOT}/configs/rl" \
    --config-name "${CONFIG}" \
    "$@"
