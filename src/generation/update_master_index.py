"""master_index_pre_sigma.parquet + sigma extraction → master_index.parquet (final).

Adds three columns: sigma_path, sigma_size_bytes, sigma_status.
sigma_path uses the symlinked /fs/ess path (consumers don't need to know it
resolves to /fs/scratch).
"""
import os
import pandas as pd
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SIGMA_DIR = Path('/fs/scratch/PAS3236/t3hot/sigma_profiles/main')
SIGMA_PATH_PREFIX = str(ROOT / 'sigma_profiles' / 'main')   # symlink target


if __name__ == "__main__":
    print("=" * 70)
    print("Master Index Update (post-sigma)")
    print("=" * 70)

    print("\n[1/6] Load master_index_pre_sigma.parquet ...")
    master = pd.read_parquet(ROOT / 'refit_data/master_index_pre_sigma.parquet')
    print(f"  rows={len(master):,}, cols={len(master.columns)}")

    print("\n[2/6] Load sigma_extraction_log.csv ...")
    log = pd.read_csv(ROOT / 'refit_data/sigma_extraction_log.csv')
    print(f"  rows={len(log):,}")
    print(f"  status distribution:")
    for s, c in log.status.value_counts().items():
        print(f"    {s}: {c:,}")

    print("\n[3/6] Scan sigma directory for valid files (size>100) ...")
    existing = {}   # cid -> size
    for entry in os.scandir(SIGMA_DIR):
        if not entry.name.endswith('.sigma'): continue
        try:
            cid = int(entry.name[:-6])
            st = entry.stat()
            if st.st_size > 100:
                existing[cid] = st.st_size
        except (ValueError, OSError):
            continue
    print(f"  valid sigma files: {len(existing):,}")

    print("\n[4/6] Add columns to master ...")
    master['sigma_path']        = master['cid'].map(lambda c: f"{SIGMA_PATH_PREFIX}/{c}.sigma" if c in existing else None)
    master['sigma_size_bytes']  = master['cid'].map(lambda c: existing.get(c, 0)).astype('int64')

    def sigma_status_for(row):
        if row['cosmo_status'] != 'ok': return 'no_cosmo'
        if row['cid'] in existing:      return 'ok'
        return 'failed'
    master['sigma_status'] = master.apply(sigma_status_for, axis=1)

    print(f"  added: sigma_path, sigma_size_bytes, sigma_status  (cols now={len(master.columns)})")

    print("\n[5/6] Statistics ...")
    print(f"\n  cosmo_status × sigma_status:")
    ct = master.groupby(['cosmo_status', 'sigma_status']).size().unstack(fill_value=0)
    print(ct.to_string())

    ok_sz = master.loc[master.sigma_status == 'ok', 'sigma_size_bytes']
    if len(ok_sz):
        print(f"\n  sigma file size (ok n={len(ok_sz):,}):")
        print(f"    min={ok_sz.min()}  median={int(ok_sz.median())}  mean={int(ok_sz.mean())}  max={ok_sz.max()}")

    print(f"\n  NIST candidates with cosmo_ok AND sigma_ok:")
    m_ok = master[(master.cosmo_status == 'ok') & (master.sigma_status == 'ok')]
    for flag in ['in_nist_gamma_inf', 'in_nist_vle', 'in_nist_sle', 'in_nist_vp', 'in_nist_mp_hfus']:
        print(f"    {flag}: {int(m_ok[flag].sum()):,}")
    core_with_sigma = m_ok['is_core_326'].sum()
    print(f"    is_core_326 (with sigma): {int(core_with_sigma):,}")

    print("\n[6/6] Save outputs ...")
    out_pq  = ROOT / 'refit_data/master_index.parquet'
    out_csv = ROOT / 'refit_data/master_index.csv'
    out_txt = ROOT / 'refit_data/master_index_summary.txt'

    master.to_parquet(out_pq, index=False, compression='snappy')
    master.to_csv(out_csv, index=False)
    print(f"  -> {out_pq} ({out_pq.stat().st_size/1024**2:.1f} MB)")
    print(f"  -> {out_csv} ({out_csv.stat().st_size/1024**2:.1f} MB)")

    lines = [
        "Master Index Final Summary",
        "=" * 50, "",
        f"Total rows: {len(master):,}",
        f"Columns: {len(master.columns)}",
        "",
        "cosmo_status × sigma_status:",
        ct.to_string(),
        "",
        "Refit candidates (cosmo_ok AND sigma_ok):",
    ]
    for flag in ['in_nist_gamma_inf', 'in_nist_vle', 'in_nist_sle', 'in_nist_vp', 'in_nist_mp_hfus']:
        lines.append(f"  {flag}: {int(m_ok[flag].sum()):,}")
    lines.append(f"  is_core_326 (with sigma): {int(core_with_sigma):,}")
    out_txt.write_text('\n'.join(lines) + '\n')
    print(f"  -> {out_txt}")

    print("\n" + "=" * 70)
    print("✅ Master index update COMPLETE")
    print("=" * 70)
