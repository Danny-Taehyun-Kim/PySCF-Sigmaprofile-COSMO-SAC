"""SLURM-array worker: process the chunk of filtered_500k.jsonl assigned to this
array element. Generates one .cosmo file per molecule. Resumable (skips existing).

Settings (final, post-validation):
  xc          = BP86
  basis       = def2-SVP
  PCM method  = COSMO
  eps         = inf (conducting limit)
  radii       = Klamt for {H,C,N,O,F,P,S,Cl}, modified_Bondi otherwise
  vdw_scale   = 1.0
  density-fit = configurable via CLI flag (--df / --no-df)

CLI:
  process_chunk.py --start N --end M  [--df]  [--out-dir ...]
  or
  process_chunk.py --array-index K --array-size A  (worker mode)
"""
import os, sys, json, time, argparse, traceback, signal

import numpy as np
from pyscf import gto, dft, solvent
from pyscf.solvent import pcm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pubchemqc_to_cosmo_bp86 import write_dmol3_cosmo_file, build_mol


BOHR = 0.529177210903
KLAMT_A = {1:1.30, 6:2.00, 7:1.83, 8:1.72, 9:1.72, 15:2.106, 16:2.16, 17:2.05}

def make_klamt_radii_table():
    base = pcm.modified_Bondi.copy()
    for z, r_A in KLAMT_A.items():
        base[z] = r_A / BOHR
    return base

KLAMT_BOHR = make_klamt_radii_table()


def run_one(record, out_path, basis='def2-SVP', xc='BP86', use_df=False):
    cid = int(record['cid'])
    res = {'cid': cid, 'heavy': record.get('heavy_atom_count'),
           'n_atoms': len(record['atomic_numbers']),
           'formula': record.get('formula', ''), 'output': out_path}
    t0 = time.time()
    try:
        mol = build_mol(record, basis=basis, verbose=0)
        mf = dft.RKS(mol, xc=xc)
        if use_df:
            mf = mf.density_fit()
        mf = solvent.PCM(mf)
        mf.with_solvent.method = 'COSMO'
        mf.with_solvent.eps = float('inf')
        mf.with_solvent.radii_table = KLAMT_BOHR
        mf.with_solvent.vdw_scale = 1.0

        e = mf.kernel()
        res['scf_s'] = time.time() - t0
        res['e_tot'] = float(e)
        res['converged'] = bool(mf.converged)
        if not mf.converged:
            res['status'] = 'scf_not_converged'; return res
        write_dmol3_cosmo_file(out_path, mf)
        res['size'] = os.path.getsize(out_path)
        res['status'] = 'ok'
    except Exception as exc:
        res['status'] = 'error'
        res['error'] = repr(exc)
        res['traceback'] = traceback.format_exc()[-2000:]
    res['total_s'] = time.time() - t0
    return res


def get_assigned_records(jsonl_path, start, end):
    """Yield records [start, end). Reads sequentially (jsonl is line-aligned)."""
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            if i < start: continue
            if i >= end: break
            yield i, json.loads(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jsonl', default='/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/data/filtered_500k.jsonl')
    p.add_argument('--out-dir', default='/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/cosmo_outputs/main')
    p.add_argument('--logs-dir', default='/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/main')
    p.add_argument('--mols-per-elem', type=int, default=1000)
    p.add_argument('--start', type=int, default=None, help='line start (inclusive)')
    p.add_argument('--end', type=int, default=None, help='line end (exclusive)')
    p.add_argument('--array-index', type=int, default=None, help='SLURM_ARRAY_TASK_ID-like')
    p.add_argument('--df', action='store_true', help='use density fitting')
    p.add_argument('--basis', default='def2-SVP')
    p.add_argument('--xc', default='BP86')
    args = p.parse_args()

    # SLURM env fallbacks
    if args.array_index is None:
        env = os.environ.get('SLURM_ARRAY_TASK_ID')
        if env is not None: args.array_index = int(env)

    if args.array_index is not None:
        args.start = args.array_index * args.mols_per_elem
        args.end = args.start + args.mols_per_elem

    if args.start is None or args.end is None:
        print("ERROR: must specify --start/--end or --array-index", file=sys.stderr)
        sys.exit(2)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    # Per-element log
    elem_id = args.array_index if args.array_index is not None else f'{args.start}-{args.end}'
    log_path = os.path.join(args.logs_dir, f'elem_{elem_id}.jsonl')
    summary_path = os.path.join(args.logs_dir, f'elem_{elem_id}.summary.json')

    print(f"[config] start={args.start} end={args.end} (lines)")
    print(f"[config] xc={args.xc} basis={args.basis} pcm=COSMO eps=inf radii=Klamt vdw_scale=1.0 df={args.df}")
    print(f"[config] out_dir={args.out_dir}")
    print(f"[config] log={log_path}")

    # Skip already-done mols (resume support)
    done_cids = set()
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r.get('status') == 'ok':
                        done_cids.add(int(r['cid']))
                except Exception: pass
    print(f"[resume] {len(done_cids)} already done (skipping)")

    n_ok = n_skip = n_fail = 0
    t_start = time.time()
    with open(log_path, 'a') as logf:
        for line_idx, rec in get_assigned_records(args.jsonl, args.start, args.end):
            cid = int(rec['cid'])
            out = os.path.join(args.out_dir, f'{cid}.cosmo')
            if cid in done_cids and os.path.exists(out):
                n_skip += 1; continue
            res = run_one(rec, out, basis=args.basis, xc=args.xc, use_df=args.df)
            res['line_idx'] = line_idx
            logf.write(json.dumps(res, default=str) + '\n')
            logf.flush()
            if res['status'] == 'ok': n_ok += 1
            else: n_fail += 1
            if (n_ok + n_fail) % 20 == 0:
                el = time.time() - t_start
                print(f"  progress: {n_ok+n_fail} done ({n_ok} ok, {n_fail} fail, {n_skip} skip) "
                      f"elapsed={el:.0f}s avg={el/max(n_ok+n_fail,1):.1f}s/mol", flush=True)

    summary = {'array_index': args.array_index, 'start': args.start, 'end': args.end,
               'n_ok': n_ok, 'n_fail': n_fail, 'n_skip': n_skip,
               'elapsed_s': time.time() - t_start,
               'config': {'xc': args.xc, 'basis': args.basis, 'df': args.df,
                          'radii': 'Klamt', 'vdw_scale': 1.0, 'pcm_method': 'COSMO', 'eps': 'inf'}}
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[done] ok={n_ok} fail={n_fail} skip={n_skip} elapsed={summary['elapsed_s']:.0f}s")


if __name__ == '__main__':
    main()
