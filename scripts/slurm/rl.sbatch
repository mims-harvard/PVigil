#!/usr/bin/env bash
#SBATCH -J pvigil_rl
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=500G
#SBATCH -t 1-00:00
#SBATCH -o slurm_pvigil_rl_%j.out
#SBATCH -e slurm_pvigil_rl_%j.err
#
# EXAMPLE — edit the header for your site (partition, account, constraints).
#
# train_rl.sh refuses to start if PVAtlas is not answering, which is the check
# that matters here: a silent retrieval outage produces a plausible-looking run.
set -euo pipefail
cd "${PVIGIL_ROOT:?set PVIGIL_ROOT to the repository root}"
exec scripts/train_rl.sh "$@"
