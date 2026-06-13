#!/bin/bash
#SBATCH --account=PAS3236
#SBATCH --partition=cpu
#SBATCH --job-name=cosmo_sanity
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=2:00:00
#SBATCH --output=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/sanity/slurm_%j.out
#SBATCH --error=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/sanity/slurm_%j.err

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

echo "[sanity] node=$(hostname)  cpus=$SLURM_CPUS_PER_TASK"
echo "[sanity] python=$(which python)"
echo "[sanity] pyscf=$(python -c 'import pyscf;print(pyscf.__version__)')"
echo "[sanity] start=$(date -Iseconds)"

PROJECT=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo
mkdir -p $PROJECT/cosmo_outputs/sanity $PROJECT/logs/sanity

python -u $PROJECT/scripts/process_chunk.py \
    --start 0 --end 20 \
    --jsonl $PROJECT/data/filtered_500k.jsonl \
    --out-dir $PROJECT/cosmo_outputs/sanity \
    --logs-dir $PROJECT/logs/sanity \
    --df

echo "[sanity] end=$(date -Iseconds)"
