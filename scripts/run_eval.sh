#!/usr/bin/env bash
# Evaluate a checkpoint on a benchmark file, through the agent loop -- the same
# loop the policy was trained in, where the model chooses its own query actions.
#
#   scripts/run_eval.sh --hf_id <path-or-hub-id> --model_key <name> \
#                       --questions <benchmark.jsonl> [--max_samples N] ...
#
# Serve the checkpoint yourself first (vLLM) on PVIGIL_API_BASE.
# Needs: PVATLAS_BASE_URL. Optional: PVIGIL_API_BASE (default localhost:30000/v1)
#
# For a single question, use `pvigil` or `python -m pvigil` instead.
. "$(dirname "$0")/_common.sh"
require PVATLAS_BASE_URL
atlas_up

exec python3 -m pvigil.inference.loop \
    --api_base "${PVIGIL_API_BASE:-http://localhost:30000/v1}" \
    --retriever_url "${PVATLAS_BASE_URL}" \
    "$@"
