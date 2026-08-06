"""Bulk σ-profile extraction from .cosmo via Bell to_sigma module.

In-process worker pool (each worker imports to_sigma once, processes many mols).
Reads master_index_pre_sigma.parquet for the cosmo_status='ok' set.

Output:
  sigma_profiles/main/<cid>.sigma             — 156-line UD-format σ-profile
  refit_data/sigma_extraction_log.csv         — per-cid status + error
"""
import os, sys, time, argparse, traceback
from multiprocessing import Pool
import pandas as pd

# Make Bell parser importable in the worker subprocess.
# Override with --cosmosac-dir or the COSMOSAC_PROFILES_DIR environment variable so the
# script is usable outside the machine it was written on; the default is the path used
# for the published production run.
DEFAULT_BELL_DIR = '/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles'
BELL_DIR = os.environ.get('COSMOSAC_PROFILES_DIR', DEFAULT_BELL_DIR)
sys.path.insert(0, BELL_DIR)

ROOT = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo'
COSMO_DIR = f'{ROOT}/cosmo_outputs/main'
SIGMA_DIR = f'{ROOT}/sigma_profiles/main'
LOG_PATH  = f'{ROOT}/refit_data/sigma_extraction_log.csv'
MASTER    = f'{ROOT}/refit_data/master_index_pre_sigma.parquet'

os.makedirs(SIGMA_DIR, exist_ok=True)


# ---- worker init: import once, share across calls ----
_to_sigma = None
def _init_worker():
    global _to_sigma
    sys.path.insert(0, BELL_DIR)
    import to_sigma
    _to_sigma = to_sigma


def extract_one(cid):
    """Returns (cid, status, err, n_lines, area, time_s)."""
    cosmo = f'{COSMO_DIR}/{cid}.cosmo'
    sigma = f'{SIGMA_DIR}/{cid}.sigma'
    if os.path.exists(sigma) and os.path.getsize(sigma) > 100:
        return (cid, 'skip', '', 0, 0.0, 0.0)
    if not os.path.exists(cosmo):
        return (cid, 'missing_cosmo', '', 0, 0.0, 0.0)
    t0 = time.time()
    try:
        dmol = _to_sigma.read_Dmol3(inpath=cosmo, num_profiles=3, averaging='Hsieh')
        _to_sigma.write_sigma(dmol, sigma)
        if not os.path.exists(sigma) or os.path.getsize(sigma) < 100:
            return (cid, 'error', 'empty_output', 0, 0.0, time.time()-t0)
        with open(sigma) as f: nlines = sum(1 for _ in f)
        # quick area sum check (skip header)
        return (cid, 'ok', '', nlines, 0.0, time.time()-t0)
    except Exception as e:
        # Bell parser may leave a partial file; clean up
        try:
            if os.path.exists(sigma) and os.path.getsize(sigma) < 100: os.remove(sigma)
        except: pass
        return (cid, 'error', f'{type(e).__name__}: {str(e)[:120]}', 0, 0.0, time.time()-t0)


def main():
    global BELL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--cids', type=int, nargs='*')
    ap.add_argument('--limit', type=int, default=None, help='process only first N cids')
    ap.add_argument('--cosmosac-dir', default=BELL_DIR,
                    help='directory containing Bell et al. to_sigma.py '
                         '(env COSMOSAC_PROFILES_DIR; default: %(default)s)')
    args = ap.parse_args()

    BELL_DIR = args.cosmosac_dir
    if BELL_DIR not in sys.path:
        sys.path.insert(0, BELL_DIR)

    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  workers: {args.workers}", flush=True)
    print(f"  cosmosac profiles dir: {BELL_DIR}", flush=True)

    # Build cid list
    if args.cids:
        cids = args.cids
    elif args.test:
        cids = [180, 241, 702, 887, 962]
    else:
        master = pd.read_parquet(MASTER, columns=['cid', 'cosmo_status'])
        cids = master.loc[master.cosmo_status == 'ok', 'cid'].tolist()

    if args.limit: cids = cids[:args.limit]
    print(f"  cids to process: {len(cids):,}", flush=True)

    t_start = time.time()
    results = []

    with Pool(args.workers, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(extract_one, cids, chunksize=200), start=1):
            results.append(r)
            if i % 20000 == 0 or i == len(cids):
                el = time.time() - t_start
                rate = i / el
                eta = (len(cids) - i) / rate / 60 if rate > 0 else float('inf')
                ok    = sum(1 for x in results if x[1] == 'ok')
                skip  = sum(1 for x in results if x[1] == 'skip')
                err   = sum(1 for x in results if x[1] == 'error')
                miss  = sum(1 for x in results if x[1] == 'missing_cosmo')
                print(f"  [{i:>7,} / {len(cids):,}]  ok={ok:>7,} skip={skip:>6,} "
                      f"err={err:>4} miss={miss:>3}  rate={rate:.0f}/s  ETA={eta:.1f}min",
                      flush=True)

    el = time.time() - t_start

    # Save log
    df = pd.DataFrame(results, columns=['cid', 'status', 'error', 'n_lines', 'area', 'time_s'])
    df.to_csv(LOG_PATH, index=False)

    print(f"\n[done] {time.strftime('%Y-%m-%d %H:%M:%S')}  elapsed={el/60:.1f}min", flush=True)
    print(df.status.value_counts().to_string(), flush=True)
    print(f"  log saved: {LOG_PATH}", flush=True)

    # Show first few errors
    errs = df[df.status == 'error']
    if len(errs):
        print(f"\n  {len(errs)} errors. First 5 unique types:")
        unique_types = errs.error.str.split(':').str[0].value_counts().head(5)
        print(unique_types.to_string())
        print(f"\n  example error rows:")
        print(errs.head(3).to_string(max_colwidth=80))


if __name__ == '__main__':
    main()
