#!/usr/bin/env python
"""Generate a COSMO-SAC sigma-profile for a NEW molecule, starting from SMILES.

The database in this repository was built from PubChemQC records, which already carry a
PM6-optimised geometry.  A molecule that is not in PubChemQC has no such geometry, so this
script reproduces it locally and then runs exactly the same quantum-chemistry and
sigma-extraction settings as the production pipeline:

    SMILES
      -> RDKit ETKDGv3 embedding + UFF pre-optimisation
      -> MOPAC PM6 geometry optimisation          (--geom pm6, default; uff | none)
      -> PySCF BP86/def2-SVP + COSMO(eps=inf), Klamt radii, vdw_scale 1.0, density fitting
      -> DMol3-style .cosmo
      -> Hsieh-averaged 3-profile .sigma          (Bell et al. 2020 to_sigma)

The COSMO block is imported from / mirrors process_chunk.py, which is the authoritative
production path.  (pubchemqc_to_cosmo_bp86.run_one() is a pilot helper that omits the
radii table, vdw_scale and density fitting; it is deliberately not used here.)

Examples
--------
    python smiles_to_sigma.py "CCO" --name ethanol --outdir ./out
    python smiles_to_sigma.py "CC(=O)C" --name acetone --geom uff --no-df
    python smiles_to_sigma.py "O" --name water --cosmosac-dir /path/to/COSMOSAC/profiles

The sigma-profiles produced here are interchangeable with the published database and must
be used together with the refitted parameters in data/sequential_final_params.json.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

# Same import pattern as process_chunk.py: make this directory importable first.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pubchemqc_to_cosmo_bp86 import ELEM, build_mol, write_dmol3_cosmo_file  # noqa: E402
from process_chunk import KLAMT_BOHR                                        # noqa: E402

Z_OF = {v: k for k, v in ELEM.items()}

COSMOSAC_HELP = (
    'cCOSMO profiles directory not found. Set COSMOSAC_PROFILES_DIR or pass '
    '--cosmosac-dir. See requirements.txt for installation instructions.')


# --------------------------------------------------------------------------- geometry
def embed_rdkit(smiles, seed=0xF00D, uff_iters=2000):
    """SMILES -> 3D coordinates (RDKit ETKDGv3 + UFF), as in the SigmaFormer generator."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'RDKit could not parse the SMILES {smiles!r}')
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
            raise RuntimeError('RDKit failed to embed a 3D conformer')
    AllChem.UFFOptimizeMolecule(mol, maxIters=uff_iters)

    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = np.array([[conf.GetAtomPosition(i).x,
                        conf.GetAtomPosition(i).y,
                        conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())])
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    n_elec = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - charge
    return symbols, coords, charge, n_elec


def find_mopac(explicit=None):
    for cand in (explicit, shutil.which('mopac'), os.path.join(sys.prefix, 'bin', 'mopac')):
        if cand and os.path.exists(cand):
            return cand
    return None


def _parse_arc(path, n_expected, symbols_expected):
    """Read 'FINAL GEOMETRY OBTAINED' from a MOPAC .arc file."""
    text = open(path, errors='replace').read()
    i = text.find('FINAL GEOMETRY OBTAINED')
    if i < 0:
        raise RuntimeError(f'no final geometry in {path}')
    syms, xyz = [], []
    for line in text[i:].splitlines():
        w = line.split()
        # e.g.  C     1.23456789 +1   0.12345678 +1   1.23456789 +1
        if len(w) >= 7 and w[0].isalpha() and len(w[0]) <= 2:
            try:
                xyz.append([float(w[1]), float(w[3]), float(w[5])])
                syms.append(w[0])
            except ValueError:
                continue
    xyz = np.array(xyz)
    if len(syms) != n_expected:
        raise RuntimeError(f'MOPAC returned {len(syms)} atoms, expected {n_expected}')
    if syms != list(symbols_expected):
        raise RuntimeError('MOPAC changed the atom ordering; refusing to continue')
    if not np.isfinite(xyz).all():
        raise RuntimeError('MOPAC returned non-finite coordinates')
    return syms, xyz


def optimize_pm6(symbols, coords, mopac_exe, workdir, keywords='PM6 PRECISE XYZ', timeout=1800):
    """MOPAC PM6 geometry optimisation. Returns the optimised coordinates."""
    stem = os.path.join(workdir, 'mol')
    with open(stem + '.mop', 'w') as f:
        f.write(f'{keywords}\nsmiles_to_sigma\n\n')
        for s, (x, y, z) in zip(symbols, coords):
            f.write(f'{s:2s} {x:14.8f} 1 {y:14.8f} 1 {z:14.8f} 1\n')
    env = dict(os.environ)
    env['PATH'] = os.path.dirname(mopac_exe) + os.pathsep + env.get('PATH', '')
    res = subprocess.run([mopac_exe, stem + '.mop'], cwd=workdir, env=env,
                         capture_output=True, text=True, timeout=timeout)
    if not os.path.exists(stem + '.arc'):
        raise RuntimeError(f'MOPAC produced no .arc (rc={res.returncode})\n'
                           f'{res.stdout[-800:]}\n{res.stderr[-800:]}')
    return _parse_arc(stem + '.arc', len(symbols), symbols)[1]


# --------------------------------------------------------------------------- COSMO
def run_cosmo(symbols, coords, out_cosmo, basis='def2-SVP', xc='BP86', use_df=True, verbose=0):
    """PySCF COSMO single point + .cosmo writer.

    Settings are those of process_chunk.run_one() (the production path):
      RKS/BP86, def2-SVP, optional density fitting, PCM method='COSMO', eps=inf,
      radii_table=KLAMT_BOHR, vdw_scale=1.0.
    """
    from pyscf import dft, solvent

    bad = sorted({s for s in symbols if s not in Z_OF})
    if bad:
        raise ValueError(
            f'element(s) {bad} are outside the parameterised set {sorted(Z_OF)}. '
            'The Klamt radii table and the Hsieh atom typing only cover H, C, N, O, F, P, S, Cl.')

    record = {'atomic_numbers': [Z_OF[s] for s in symbols],
              'coordinates': [list(map(float, r)) for r in coords]}
    mol = build_mol(record, basis=basis, verbose=verbose)

    mf = dft.RKS(mol, xc=xc)
    if use_df:
        mf = mf.density_fit()
    mf = solvent.PCM(mf)
    mf.with_solvent.method = 'COSMO'
    mf.with_solvent.eps = float('inf')
    mf.with_solvent.radii_table = KLAMT_BOHR
    mf.with_solvent.vdw_scale = 1.0

    e_tot = mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    f_eps, n_seg, A_tot, V_tot, E_tot, E_diel, sum_q = write_dmol3_cosmo_file(out_cosmo, mf)
    return dict(e_tot=float(e_tot), n_segments=int(n_seg), area_A2=float(A_tot),
                volume_A3=float(V_tot), e_diel=float(E_diel), sum_q=float(sum_q))


# --------------------------------------------------------------------------- sigma
def resolve_cosmosac_dir(explicit=None):
    """Locate Bell et al. to_sigma.py. No cluster-specific fallback: the user must say
    where COSMOSAC lives, via --cosmosac-dir or COSMOSAC_PROFILES_DIR."""
    d = explicit or os.environ.get('COSMOSAC_PROFILES_DIR')
    if not d:
        raise SystemExit(COSMOSAC_HELP)
    if not os.path.isfile(os.path.join(d, 'to_sigma.py')):
        raise SystemExit(f'{COSMOSAC_HELP}\n  (looked for to_sigma.py in {d!r})')
    return d


def extract_sigma(in_cosmo, out_sigma, cosmosac_dir):
    """.cosmo -> 3-profile Hsieh-averaged .sigma, via Bell et al. to_sigma."""
    if cosmosac_dir not in sys.path:
        sys.path.insert(0, cosmosac_dir)
    try:
        import to_sigma
    except ImportError as exc:
        raise SystemExit(f'cannot import to_sigma from {cosmosac_dir!r} ({exc}).\n{COSMOSAC_HELP}')
    dmol = to_sigma.read_Dmol3(inpath=in_cosmo, num_profiles=3, averaging='Hsieh')
    to_sigma.write_sigma(dmol, out_sigma)
    return dmol


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description='SMILES -> .cosmo -> .sigma using the settings of this database.')
    ap.add_argument('smiles', help='SMILES string, e.g. "CCO"')
    ap.add_argument('--name', default=None, help='output basename (default: sanitised SMILES)')
    ap.add_argument('--outdir', default='.', help='output directory (default: .)')
    ap.add_argument('--geom', choices=['pm6', 'uff', 'none'], default='pm6',
                    help="geometry treatment: 'pm6' MOPAC PM6 (default, matches the database "
                         "level of theory), 'uff' RDKit UFF only, 'none' raw ETKDG embedding")
    ap.add_argument('--basis', default='def2-SVP')
    ap.add_argument('--xc', default='BP86')
    ap.add_argument('--no-df', action='store_true', help='disable density fitting (production used DF)')
    ap.add_argument('--cosmosac-dir', default=None,
                    help='directory containing Bell et al. to_sigma.py. Required unless the '
                         'COSMOSAC_PROFILES_DIR environment variable is set; see requirements.txt')
    ap.add_argument('--no-keep-cosmo', dest='keep_cosmo', action='store_false',
                    help='delete the intermediate .cosmo file (kept by default)')
    ap.set_defaults(keep_cosmo=True)
    ap.add_argument('--mopac', default=None, help='path to the mopac executable')
    ap.add_argument('--seed', type=int, default=0xF00D, help='RDKit embedding seed')
    ap.add_argument('--verbose', type=int, default=0, help='PySCF verbosity')
    args = ap.parse_args()

    # fail fast, before spending minutes on the SCF
    cosmosac_dir = resolve_cosmosac_dir(args.cosmosac_dir)

    name = args.name or ''.join(c if c.isalnum() else '_' for c in args.smiles)[:48]
    os.makedirs(args.outdir, exist_ok=True)
    out_cosmo = os.path.join(args.outdir, f'{name}.cosmo')
    out_sigma = os.path.join(args.outdir, f'{name}.sigma')
    use_df = not args.no_df

    print('=' * 72)
    print(f'smiles_to_sigma: {args.smiles}   -> {name}')
    print('=' * 72)
    print(f'  geometry     : {args.geom}')
    print(f'  QM           : {args.xc}/{args.basis}, COSMO eps=inf, Klamt radii, '
          f'vdw_scale=1.0, density_fit={use_df}')
    print(f'  sigma        : 3 profiles, Hsieh averaging')
    print(f'  cosmosac dir : {cosmosac_dir}')
    t_all = time.time()

    # 1. RDKit
    t0 = time.time()
    symbols, coords, charge, n_elec = embed_rdkit(args.smiles, seed=args.seed)
    print(f'\n[1/4] RDKit ETKDGv3 + UFF        {len(symbols):3d} atoms   '
          f'{time.time()-t0:6.2f}s')
    if charge != 0:
        raise SystemExit(f'net formal charge is {charge}; this pipeline is restricted to '
                         'neutral closed-shell species (as is the database).')
    if n_elec % 2:
        raise SystemExit('odd electron count (open shell); not supported.')

    # 2. geometry
    t0 = time.time()
    if args.geom == 'pm6':
        mopac_exe = find_mopac(args.mopac)
        if mopac_exe is None:
            raise SystemExit('mopac not found. Install it (conda install -c conda-forge mopac), '
                             'pass --mopac /path/to/mopac, or use --geom uff.')
        with tempfile.TemporaryDirectory(prefix='s2s_mopac_') as wd:
            coords = optimize_pm6(symbols, coords, mopac_exe, wd)
        print(f'[2/4] MOPAC PM6 optimisation     {os.path.basename(mopac_exe)}      '
              f'{time.time()-t0:6.2f}s')
    else:
        print(f'[2/4] geometry kept as-is ({args.geom})               {time.time()-t0:6.2f}s')

    # 3. COSMO
    t0 = time.time()
    info = run_cosmo(symbols, coords, out_cosmo, basis=args.basis, xc=args.xc,
                     use_df=use_df, verbose=args.verbose)
    print(f'[3/4] PySCF COSMO single point   {info["n_segments"]:5d} segments  '
          f'{time.time()-t0:6.2f}s')
    print(f'        E_tot = {info["e_tot"]:.6f} Ha   cavity {info["area_A2"]:.3f} A^2 / '
          f'{info["volume_A3"]:.3f} A^3   sum_q = {info["sum_q"]:+.5f} e')

    # 4. sigma
    t0 = time.time()
    extract_sigma(out_cosmo, out_sigma, cosmosac_dir)
    n_lines = sum(1 for _ in open(out_sigma))
    print(f'[4/4] Hsieh sigma extraction     {n_lines:5d} lines     {time.time()-t0:6.2f}s')
    if n_lines != 156:
        print(f'  WARNING: expected 156 lines (3 header + 3x51), got {n_lines}')

    psigma = np.loadtxt(out_sigma, comments='#', usecols=1)
    nhb, oh, ot = psigma[:51].sum(), psigma[51:102].sum(), psigma[102:].sum()
    total = nhb + oh + ot
    print(f'        sub-profile areas: NHB {nhb:8.3f}  OH {oh:7.3f}  OT {ot:7.3f}  '
          f'total {total:8.3f} A^2')
    if not np.isfinite(psigma).all():
        print('  WARNING: non-finite entries in the sigma profile')
    if (psigma < 0).any():
        print(f'  WARNING: {(psigma < 0).sum()} negative bins')

    if not args.keep_cosmo:
        os.remove(out_cosmo)
    print(f'\nwrote {out_sigma}' + (f'\nwrote {out_cosmo}' if args.keep_cosmo else ''))
    print(f'total {time.time()-t_all:.2f}s')
    print('\nNOTE: use this profile with the refitted parameters in '
          'data/sequential_final_params.json, not the Hsieh-2010 defaults.')


if __name__ == '__main__':
    main()
