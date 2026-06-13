#!/bin/bash
#SBATCH --account=PAS3236
#SBATCH --partition=cpu-exp
#SBATCH --job-name=sigma_extract
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=100G
#SBATCH --time=2:00:00
#SBATCH --output=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/sigma_extract_%j.out
#SBATCH --error=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/sigma_extract_%j.err

set -euo pipefail

echo "[slurm] start=$(date -Iseconds)  node=$(hostname)  job=$SLURM_JOB_ID"

# env
export TMPDIR=/fs/ess/PAS3236/t3hot/tmp
source /users/PAS3236/t3hot/miniconda3/etc/profile.d/conda.sh
conda activate pyscf-env

cd /fs/ess/PAS3236/t3hot/pubchemqc_cosmo

# Each worker single-threaded (we already have 48 worker processes)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -u scripts/extract_all_sigmas.py --workers 48

echo "[slurm] end=$(date -Iseconds)"
