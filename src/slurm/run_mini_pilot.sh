#!/bin/bash
#SBATCH --account=PAS3236
#SBATCH --partition=cpu
#SBATCH --job-name=cosmo_mini
#SBATCH --array=0%1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=08:00:00
#SBATCH --output=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/main/slurm_%A_%a.out
#SBATCH --error=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/main/slurm_%A_%a.err
# ---------------------------------------------------------------------------
# Mini pilot: 100 mols (1 array element × 100 mols/elem).
# Purpose: verify production settings on a representative 100-mol slice
# before committing to 5K or full 362K array. Walltime 8h is loose to be safe.
# Uses cosmo_outputs/main/ — these become legitimate production outputs and
# will be skipped on the full submit (resume support).
# ---------------------------------------------------------------------------

set -euo pipefail

export HF_HOME=/fs/ess/PAS3236/t3hot/hf_cache
export HF_HUB_CACHE=/fs/ess/PAS3236/t3hot/hf_cache
export HF_DATASETS_CACHE=/fs/ess/PAS3236/t3hot/hf_cache
export PYSCF_TMPDIR=/fs/ess/PAS3236/t3hot/pyscf_tmp
export TMPDIR=/fs/ess/PAS3236/t3hot/tmp
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

source /users/PAS3236/t3hot/miniconda3/etc/profile.d/conda.sh
conda activate pyscf-env

PROJECT=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo
mkdir -p $PROJECT/logs/main $PROJECT/cosmo_outputs/main

echo "[slurm] job $SLURM_JOB_ID  array $SLURM_ARRAY_JOB_ID/$SLURM_ARRAY_TASK_ID"
echo "[slurm] node $(hostname)  cpus $SLURM_CPUS_PER_TASK  mem $SLURM_MEM_PER_NODE MB"
echo "[slurm] start $(date -Iseconds)"

python -u $PROJECT/scripts/process_chunk.py \
    --array-index $SLURM_ARRAY_TASK_ID \
    --mols-per-elem 100 \
    --jsonl  $PROJECT/data/filtered_500k.jsonl \
    --out-dir $PROJECT/cosmo_outputs/main \
    --logs-dir $PROJECT/logs/main \
    --df

echo "[slurm] end $(date -Iseconds)"
