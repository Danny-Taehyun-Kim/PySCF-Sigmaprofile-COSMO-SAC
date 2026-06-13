"""Build master_index_pre_sigma.csv (+.parquet) consolidating all per-mol metadata.

Phases:
  A. base table from filtered_500k.jsonl (cid, smiles, formula, heavy, mass, atomic_nums)
  B. per-mol log status from logs/main/elem_*.jsonl (status, scf_s, e_tot)
  C. .cosmo header parse (area, volume, n_segments, sum_q, e_diel) — parallel
  D. CAS reverse-map + NIST flags
  E. RDKit chemical family classification
  F. save CSV + Parquet + summary
"""
import os, sys, glob, json, re, time, multiprocessing as mp
import numpy as np
import pandas as pd

ROOT = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo'
JSONL = f'{ROOT}/data/filtered_500k.jsonl'
COSMO_DIR = f'{ROOT}/cosmo_outputs/main'
LOG_DIR   = f'{ROOT}/logs/main'
REFIT     = f'{ROOT}/refit_data'
OUT_CSV  = f'{REFIT}/master_index_pre_sigma.csv'
OUT_PARQ = f'{REFIT}/master_index_pre_sigma.parquet'
OUT_TXT  = f'{REFIT}/master_index_summary.txt'

ELEM = {1:'H', 6:'C', 7:'N', 8:'O', 9:'F', 15:'P', 16:'S', 17:'Cl'}


# -------- Phase A: base table from JSONL --------
def phase_a():
    print("[A] streaming filtered_500k.jsonl ...", flush=True)
    rows = []
    with open(JSONL) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            zs = r['atomic_numbers']
            unique_z = set(zs)
            rows.append({
                'index_no': i + 1,
                'cid': int(r['cid']),
                'smiles': r.get('smiles', ''),
                'molecular_formula': r.get('formula', ''),
                'molecular_mass': float(r['molecular_mass']),
                'heavy_atom_count': int(r['heavy_atom_count']),
                'total_atom_count': len(zs),
                'has_H':  1 in unique_z,
                'has_C':  6 in unique_z,
                'has_N':  7 in unique_z,
                'has_O':  8 in unique_z,
                'has_F':  9 in unique_z,
                'has_P':  15 in unique_z,
                'has_S':  16 in unique_z,
                'has_Cl': 17 in unique_z,
            })
    df = pd.DataFrame(rows)
    print(f"  {len(df):,} rows", flush=True)
    return df


# -------- Phase B: per-mol log status --------
def phase_b():
    print("[B] reading elem_*.jsonl logs ...", flush=True)
    log_records = {}
    for lf in sorted(glob.glob(f'{LOG_DIR}/elem_*.jsonl')):
        for line in open(lf):
            if not line.strip(): continue
            try:
                r = json.loads(line)
                cid = int(r['cid'])
                # Keep first (chronologically — only re-runs would duplicate)
                if cid not in log_records:
                    log_records[cid] = {
                        'log_status': r.get('status', '?'),
                        'compute_time_sec': float(r.get('total_s', 0)) if r.get('total_s') else np.nan,
                        'scf_seconds': float(r.get('scf_s', 0)) if r.get('scf_s') else np.nan,
                        'log_e_tot_au': float(r['e_tot']) if r.get('e_tot') is not None else np.nan,
                        'converged': bool(r.get('converged', False)) if r.get('converged') is not None else False,
                    }
            except Exception:
                continue
    print(f"  {len(log_records):,} cid log entries", flush=True)
    return log_records


# -------- Phase C: parallel .cosmo header parse --------
HEADER_PATTERNS = {
    're_etot':  re.compile(r"Total energy \(a\.u\.\)\s*=\s*([-\d.]+)"),
    're_ediel': re.compile(r"Dielectric energy \(a\.u\.\)\s*=\s*([-\d.]+)"),
    're_area':  re.compile(r"Total surface area of cavity \(A\*\*2\)\s*=\s*([\d.]+)"),
    're_vol':   re.compile(r"Total volume of cavity \(A\*\*3\)\s*=\s*([\d.]+)"),
    're_nseg':  re.compile(r"Number of Segments\s*=\s*(\d+)"),
    're_sumq':  re.compile(r"Sum of polarization charges\s*=\s*([-\d.]+)"),
}

def parse_cosmo_header(path):
    """Read first ~40 lines and extract numeric fields."""
    cid = int(os.path.splitext(os.path.basename(path))[0])
    try:
        with open(path) as f:
            text = f.read(4096)   # first 4 KB is more than enough
        size = os.path.getsize(path)
        out = {'cid': cid, 'cosmo_size_bytes': size}
        m = HEADER_PATTERNS['re_etot'].search(text);  out['total_energy_au']    = float(m.group(1)) if m else np.nan
        m = HEADER_PATTERNS['re_ediel'].search(text); out['dielectric_energy_au'] = float(m.group(1)) if m else np.nan
        m = HEADER_PATTERNS['re_area'].search(text);  out['cavity_area_A2']      = float(m.group(1)) if m else np.nan
        m = HEADER_PATTERNS['re_vol'].search(text);   out['cavity_volume_A3']    = float(m.group(1)) if m else np.nan
        m = HEADER_PATTERNS['re_nseg'].search(text);  out['n_segments']          = int(m.group(1)) if m else -1
        m = HEADER_PATTERNS['re_sumq'].search(text);  out['sum_polarization_q']  = float(m.group(1)) if m else np.nan
        return out
    except Exception as e:
        return {'cid': cid, 'cosmo_size_bytes': -1, 'error': str(e)[:60]}


def phase_c():
    print("[C] parallel parsing of .cosmo headers ...", flush=True)
    paths = glob.glob(f'{COSMO_DIR}/*.cosmo')
    n = len(paths)
    print(f"  {n:,} .cosmo files", flush=True)
    t0 = time.time()
    with mp.Pool(processes=8) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(parse_cosmo_header, paths, chunksize=200), start=1):
            results.append(r)
            if i % 50000 == 0:
                el = time.time() - t0
                print(f"  {i:,} / {n:,}  ({el:.0f}s, {i/el:.0f}/s)", flush=True)
    el = time.time() - t0
    print(f"  done {n:,} in {el:.0f}s ({n/el:.0f}/s)", flush=True)
    return pd.DataFrame(results)


# -------- Phase D: CAS reverse-map + NIST flags --------
def phase_d():
    print("[D] loading cas_to_cid + NIST data ...", flush=True)
    cas2cid = pd.read_csv(f'{REFIT}/cas_to_cid.csv', low_memory=False)
    cid2cas = (cas2cid.dropna(subset=['cid'])
                       .astype({'cid': 'int64'})
                       .groupby('cid')['cas_hyphen'].first()
                       .to_dict())
    print(f"  CID->CAS lookup: {len(cid2cas):,}", flush=True)

    def to_int(x):
        return pd.to_numeric(x, errors='coerce').dropna().astype(int)

    def cas_set(csv_path, cols):
        s = set()
        df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
        for c in cols:
            s |= set(to_int(df[c]).tolist())
        return s

    nist = {}
    nist['gamma_inf'] = cas_set(f'{REFIT}/gamma_inf/gamma_infinite_all.csv', ['CASRN1','CASRN2'])
    nist['vle']       = cas_set(f'{REFIT}/vle/vle_binary_all.csv',          ['CASRN1','CASRN2'])
    nist['sle']       = cas_set(f'{REFIT}/sle/sle_binary_all.csv',          ['CASRN1','CASRN2'])
    nist['vp']        = cas_set(f'{REFIT}/vaporpressure/vapor_pressure_all.csv', ['CASRN'])
    nist['mp_hfus']   = cas_set(f'{REFIT}/meltingpoint_Hfus/melting_point_hfus_all.csv', ['CASRN'])

    # Build CID-keyed maps:  cid -> set of nist datasets it appears in
    # via the CAS reverse map (cid -> cas_hyphen) + nist int sets
    cas2cid['cas_int'] = cas2cid['cas'].astype(int)
    cid_to_in = {}   # cid -> set of dataset labels
    for cid_grp, sub in cas2cid.dropna(subset=['cid']).astype({'cid':'int64'}).groupby('cid'):
        cas_ints = set(sub['cas_int'].tolist())
        s = set()
        for k, nset in nist.items():
            if cas_ints & nset:
                s.add(k)
        if s:
            cid_to_in[int(cid_grp)] = s

    # Core 326 cids: all 5 datasets + in σ-DB (already in core_benchmark.csv)
    core = pd.read_csv(f'{REFIT}/core_benchmark.csv')
    core_cids = set(core['cid'].astype(int).tolist())
    print(f"  in NIST (any): {len(cid_to_in):,} cids", flush=True)
    print(f"  core 326 cids: {len(core_cids):,}", flush=True)
    return cid2cas, cid_to_in, core_cids


# -------- Phase E: chemical family via RDKit --------
def phase_e(smiles_list):
    print("[E] RDKit chemical family classification ...", flush=True)
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    # SMARTS patterns (priority order: most-specific first; fallthrough = 'other')
    SMARTS = [
        ('carboxylic_acid', '[CX3](=O)[OX2H1]'),
        ('amide',           '[CX3](=O)[NX3]'),
        ('ester',           '[CX3](=O)[OX2][CX4]'),
        ('aldehyde',        '[CX3H1](=O)[#6]'),
        ('ketone',          '[CX3](=O)([#6])[#6]'),
        ('alcohol',         '[CX4][OX2H1]'),
        ('phenol',          'c[OX2H1]'),
        ('ether',           '[CX4][OX2][CX4]'),
        ('amine',           '[NX3;H2,H1;!$(NC=O)][CX4]'),
        ('nitrile',         '[CX2]#N'),
        ('nitro',           '[NX3+](=O)[O-]'),
        ('halide',          '[CX4][F,Cl,Br,I]'),
        ('aromatic',        'c1ccccc1'),
        ('alkene',          '[CX3]=[CX3]'),
        ('alkyne',          '[CX2]#[CX2]'),
        ('alkane',          '[CX4][CX4]'),
    ]
    pats = [(n, Chem.MolFromSmarts(s)) for n, s in SMARTS]

    n = len(smiles_list)
    out = []
    cnt = 0
    for s in smiles_list:
        cnt += 1
        if cnt % 50000 == 0: print(f"  {cnt:,}/{n:,}", flush=True)
        try:
            mol = Chem.MolFromSmiles(s)
            if mol is None: out.append('invalid'); continue
            matched = []
            for name, pat in pats:
                if pat is not None and mol.HasSubstructMatch(pat):
                    matched.append(name)
            if not matched:
                out.append('other')
            elif len(matched) == 1:
                out.append(matched[0])
            else:
                # multiple — first match (highest priority above) + 'multifunctional' tag
                out.append(matched[0] + '+')   # '+' means more groups present
        except Exception:
            out.append('error')
    return out


# -------- Phase F: assemble + save --------
def main():
    t_start = time.time()

    df  = phase_a()
    log = phase_b()
    cosmo = phase_c()
    cid2cas, cid_to_in, core_cids = phase_d()

    print("[F] assembling ...", flush=True)
    # Phase B merge
    df['log_status']        = df['cid'].map({c: r['log_status']        for c, r in log.items()})
    df['compute_time_sec']  = df['cid'].map({c: r['compute_time_sec']  for c, r in log.items()})
    df['scf_seconds']       = df['cid'].map({c: r['scf_seconds']       for c, r in log.items()})
    df['log_e_tot_au']      = df['cid'].map({c: r['log_e_tot_au']      for c, r in log.items()})
    df['converged']         = df['cid'].map({c: r['converged']         for c, r in log.items()}).fillna(False)

    # Phase C merge
    df = df.merge(cosmo, on='cid', how='left')

    # cosmo_status synthesizes log_status + file existence
    df['cosmo_status'] = np.where(df['cosmo_size_bytes'].fillna(-1) > 0,
                                   'ok',
                                   np.where(df['log_status'].eq('scf_not_converged'), 'scf_failed',
                                            'missing'))
    df['cosmo_path'] = df['cid'].apply(lambda c: f'cosmo_outputs/main/{c}.cosmo')

    # Method tags (constant)
    df['method'] = 'BP86/def2-SVP+COSMO_eps_inf//PM6'
    df['basis_set'] = 'def2-SVP'
    df['functional'] = 'BP86'
    df['cavity_radii'] = 'Klamt'

    # CAS RN reverse-map
    df['cas_rn'] = df['cid'].map(cid2cas)

    # NIST flags
    for k in ['gamma_inf', 'vle', 'sle', 'vp', 'mp_hfus']:
        df[f'in_nist_{k}'] = df['cid'].map(lambda c: k in cid_to_in.get(c, set())).fillna(False)
    df['is_core_326'] = df['cid'].isin(core_cids)

    # σ-profile placeholders (Phase B of the larger plan)
    df['sigma_path'] = pd.NA
    df['sigma_status'] = pd.NA

    # Chemical family
    families = phase_e(df['smiles'].tolist())
    df['chemical_family'] = families

    # Reorder columns for readability
    column_order = [
        'index_no', 'cid', 'cas_rn', 'smiles', 'molecular_formula',
        'molecular_mass', 'heavy_atom_count', 'total_atom_count', 'chemical_family',
        'has_H','has_C','has_N','has_O','has_F','has_P','has_S','has_Cl',
        'cosmo_path', 'cosmo_status', 'cosmo_size_bytes',
        'total_energy_au', 'dielectric_energy_au',
        'cavity_area_A2', 'cavity_volume_A3', 'n_segments', 'sum_polarization_q',
        'compute_time_sec', 'scf_seconds', 'log_e_tot_au', 'converged',
        'method', 'basis_set', 'functional', 'cavity_radii',
        'in_nist_gamma_inf','in_nist_vle','in_nist_sle','in_nist_vp','in_nist_mp_hfus',
        'is_core_326',
        'sigma_path', 'sigma_status',
    ]
    df = df[column_order]

    # ---- save ----
    print(f"[F] saving CSV ({len(df):,} rows) ...", flush=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"  -> {OUT_CSV} ({os.path.getsize(OUT_CSV)/1e6:.1f} MB)", flush=True)

    print(f"[F] saving Parquet ...", flush=True)
    df.to_parquet(OUT_PARQ, index=False, compression='snappy')
    print(f"  -> {OUT_PARQ} ({os.path.getsize(OUT_PARQ)/1e6:.1f} MB)", flush=True)

    # ---- summary ----
    summary = []
    P = lambda *a: summary.append(' '.join(str(x) for x in a))
    P(f"=== master_index_pre_sigma summary ===")
    P(f"build time: {time.time()-t_start:.0f}s")
    P(f"rows: {len(df):,}")
    P(f"")
    P(f"--- cosmo_status ---")
    for k, v in df['cosmo_status'].value_counts().items():
        P(f"  {k}: {v:,}")
    P(f"")
    P(f"--- chemical_family (top 15) ---")
    for k, v in df['chemical_family'].value_counts().head(15).items():
        P(f"  {k}: {v:,}")
    P(f"")
    P(f"--- NIST flags ---")
    for col in ['in_nist_gamma_inf','in_nist_vle','in_nist_sle','in_nist_vp','in_nist_mp_hfus','is_core_326']:
        P(f"  {col}: {int(df[col].sum()):,}")
    P(f"")
    ok = df[df['cosmo_status'] == 'ok']
    P(f"--- cavity stats (cosmo_status=ok, n={len(ok):,}) ---")
    for col in ['cavity_area_A2','cavity_volume_A3','n_segments','sum_polarization_q','compute_time_sec']:
        v = ok[col].dropna()
        if len(v):
            P(f"  {col}: min={v.min():.3g} median={v.median():.3g} mean={v.mean():.3g} max={v.max():.3g}")

    txt = '\n'.join(summary)
    with open(OUT_TXT, 'w') as f: f.write(txt + '\n')
    print(txt)
    print(f"\nsummary -> {OUT_TXT}")


if __name__ == '__main__':
    main()
