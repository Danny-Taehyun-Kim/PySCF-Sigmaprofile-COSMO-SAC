#!/bin/bash
# Submit a small pilot array (5 elements = 5,000 molecules) before full run.
# Verify wall-time / memory / disk / SCF success rate match expectations,
# THEN submit the full array.

set -euo pipefail

PROJECT=/fs/ess/PAS3236/t3hot/pubchemqc_cosmo

# Sanity preflight on login node
echo "=== Preflight checks ==="
test -f $PROJECT/data/filtered_500k.jsonl || { echo "missing filtered_500k.jsonl"; exit 1; }
test -f $PROJECT/scripts/process_chunk.py || { echo "missing process_chunk.py"; exit 1; }
test -f $PROJECT/scripts/run_cosmo_array.sh || { echo "missing run_cosmo_array.sh"; exit 1; }
mkdir -p $PROJECT/logs/main $PROJECT/cosmo_outputs/main
N_LINES=$(wc -l < $PROJECT/data/filtered_500k.jsonl)
echo "  filtered_500k.jsonl: $N_LINES records"
echo "  expected total array elements at 1000 mols/elem: $(((N_LINES + 999) / 1000))"

# Submit pilot: 5 elements (0..4), all running concurrently
echo ""
echo "=== Submitting pilot (5 elements, %5 concurrency) ==="
JOB_ID=$(sbatch --parsable --array=0-4%5 $PROJECT/scripts/run_cosmo_array.sh)
echo "Pilot job id: $JOB_ID"
echo ""
echo "Watch progress:"
echo "  squeue -j $JOB_ID"
echo "  tail -f $PROJECT/logs/main/slurm_${JOB_ID}_0.out"
echo "  ls $PROJECT/cosmo_outputs/main/ | wc -l   # new .cosmo files appearing"
echo ""
echo "After pilot completes, inspect:"
echo "  for i in 0 1 2 3 4; do"
echo "    echo \"--- elem \$i ---\""
echo "    cat $PROJECT/logs/main/elem_\$i.summary.json"
echo "  done"
echo ""
echo "If pilot OK (n_ok ~1000/elem, no SCF non-convergence storms),"
echo "submit the rest of the array:"
echo "  sbatch --array=5-362%50 $PROJECT/scripts/run_cosmo_array.sh"
