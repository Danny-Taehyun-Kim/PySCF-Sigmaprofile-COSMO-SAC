#!/bin/bash
#SBATCH --account=PAS3236
#SBATCH --partition=cpu
#SBATCH --job-name=cosmo_resume
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/sanity/slurm_resume_%j.out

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
echo "[resume-test] start=$(date -Iseconds)"
python -u $PROJECT/scripts/process_chunk.py \
    --start 0 --end 20 \
    --jsonl $PROJECT/data/filtered_500k.jsonl \
    --out-dir $PROJECT/cosmo_outputs/sanity \
    --logs-dir $PROJECT/logs/sanity \
    --df
echo "[resume-test] end=$(date -Iseconds)"
