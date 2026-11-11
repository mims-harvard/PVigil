#!/usr/bin/env bash
# Build the SFT or RL parquet files into $PVIGIL_DATA_DIR.
#
#   scripts/prepare_data.sh sft --input episodes.jsonl
#   scripts/prepare_data.sh rl  --tasks tasks.jsonl --pass-at-k 4 --balance
#
# Both take the file YOU supply; neither knows the name of any corpus. The
# fields each one reads are in guide/data.md.
#
# Neither the source corpora nor the generated parquet are distributed with this
# repository. guide/data.md says what each step expects and what cannot be shared.
. "$(dirname "$0")/_common.sh"
require PVIGIL_DATA_DIR
mkdir -p "${PVIGIL_DATA_DIR}"

case "${1:-}" in
    sft) shift; exec python3 -m pvigil.data.build_sft_dataset --out-dir "${PVIGIL_DATA_DIR}" "$@" ;;
    rl)  shift; exec python3 -m pvigil.data.build_rl_dataset --out-dir "${PVIGIL_DATA_DIR}" "$@" ;;
    *)   echo "usage: $0 {sft|rl} [args...]" >&2; exit 1 ;;
esac
