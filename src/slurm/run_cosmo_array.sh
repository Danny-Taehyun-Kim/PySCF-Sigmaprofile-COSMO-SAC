#!/bin/bash
#SBATCH --account=PAS3236
#SBATCH --partition=cpu
#SBATCH --job-name=cosmo
#SBATCH --array=0-362%50
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=4-00:00:00
#SBATCH --output=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/main/slurm_%A_%a.out
#SBATCH --error=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/main/slurm_%A_%a.err
# ---------------------------------------------------------------------------
# PubChemQC -> COSMO σ-profile main array job.
# Submits one array element per 1000 molecules (total ~363 elements for 362K).
# Concurrency: 50 simultaneous tasks (%50). Adjust to %20 / %100 / %200 as needed.
#
# Per-element wall budget: 4 days. With DF-applied weighted-avg 171 s/mol on
# 4 cores, 1000 mols ≈ 47.5 h; safety margin enough for h=19 outliers.
#
# Usage:
#   sbatch run_cosmo_array.sh                        # full submit (all 363 elems)
#   sbatch --array=0-4%5 run_cosmo_array.sh          # pilot: 5 elems = 5K mols
#   sbatch --array=0-362%100 run_cosmo_array.sh      # higher concurrency
# ---------------------------------------------------------------------------

set -euo pipefail

# Cache redirects (in case .bashrc not sourced in non-interactive shell)
export HF_HOME=/fs/ess/PAS3236/t3hot/hf_cache
export HF_HUB_CACHE=/fs/ess/PAS3236/t3hot/hf_cache
export HF_DATASETS_CACHE=/fs/ess/PAS3236/t3hot/hf_cache
export PYSCF_TMPDIR=/fs/ess/PAS3236/t3hot/pyscf_tmp
export TMPDIR=/fs/ess/PAS3236/t3hot/tmp

# Threading: match --cpus-per-task. Don't oversubscribe.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

# Activate conda env (non-interactive shells do not auto-source .bashrc)
source /users/PAS3236/t3hot/miniconda3/etc/profile.d/conda.sh
conda activate pyscf-env

PROJECT=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo
SCRIPT=$PROJECT/scripts/process_chunk.py

mkdir -p $PROJECT/logs/main $PROJECT/cosmo_outputs/main

echo "[slurm] job $SLURM_JOB_ID  array $SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"
echo "[slurm] node $(hostname)  cpus $SLURM_CPUS_PER_TASK  mem $SLURM_MEM_PER_NODE MB"
echo "[slurm] start $(date -Iseconds)"

# DF flag: ON. Validated 2026-04-30 against no-DF on 7 mols (water..C9H13N5O3):
#   max σ-profile L∞ = 0.0273 Å²/bin (< 0.05 threshold)
#   max ΔE = 0.001 Ha, max ΔA = 0%
#   speedup 1.28-1.44× for h≥15 (which dominate compute time)
USE_DF_FLAG="--df"

python -u $SCRIPT \
    --array-index $SLURM_ARRAY_TASK_ID \
    --mols-per-elem 1000 \
    --jsonl  $PROJECT/data/filtered_500k.jsonl \
    --out-dir $PROJECT/cosmo_outputs/main \
    --logs-dir $PROJECT/logs/main \
    $USE_DF_FLAG

echo "[slurm] end $(date -Iseconds)"
