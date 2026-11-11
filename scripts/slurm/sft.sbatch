#!/usr/bin/env bash
#SBATCH -J pvigil_sft
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH -t 0-16:00
#SBATCH -o slurm_pvigil_sft_%j.out
#SBATCH -e slurm_pvigil_sft_%j.err
#
# EXAMPLE — edit the header for your site (partition, account, constraints).
set -euo pipefail
cd "${PVIGIL_ROOT:?set PVIGIL_ROOT to the repository root}"
exec scripts/train_sft.sh "$@"
