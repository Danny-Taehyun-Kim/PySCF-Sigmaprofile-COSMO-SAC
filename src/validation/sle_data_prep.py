#!/usr/bin/env python
"""Phase C-5 Step 5a: SLE Data Exploration + Diverse Solute Candidates."""
import pandas as pd
import numpy as np
from pathlib import Path
import json
import re
import glob

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')


if __name__ == "__main__":
    print("=" * 70)
    print("Phase C-5 Step 5a: SLE Data Exploration")
    print("=" * 70)

    # ----- 1. Load NIST SLE -----
    print("\n[1/8] Loading NIST SLE data ...")
    sle_path = ROOT / 'refit_data/sle/sle_binary_all.csv'
    sle = pd.read_csv(sle_path, low_memory=False)
    print(f"  Loaded: {sle_path}")
    print(f"  Total: {len(sle):,} records")
    print(f"  Columns: {list(sle.columns)}")

    # ----- 2. CAS-RN format -----
    def fmt_cas(cas):
        if pd.isna(cas): return None
        # CASRN columns become float64 when any row has NaN — cast to int first to avoid '50000.0' → '5000-0.-0'
        try:
            s = str(int(cas))
        except (TypeError, ValueError):
            s = str(cas).strip()
        if '-' in s: return s
        if len(s) >= 5: return f"{s[:-3]}-{s[-3:-1]}-{s[-1]}"
        return None

    # Per NIST convention: CASRN1 = solute (first column, the one whose Tm/Hfus matters),
    # CASRN2 = solvent. Confirmed by inspection (e.g., formaldehyde + diethyl ether, X1=1 at solute Tm).
    sle['CAS_solute']  = sle['CASRN1'].apply(fmt_cas)
    sle['CAS_solvent'] = sle['CASRN2'].apply(fmt_cas)
    print(f"  Using CASRN1=solute, CASRN2=solvent")

    # ----- 3. Reference DBs -----
    print("\n[2/8] Loading reference databases ...")
    master = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    master_ok = master[master.sigma_status == 'ok'].copy()
    master_ok['cas_rn'] = master_ok['cas_rn'].astype(str)
    our_cas_set = set(master_ok['cas_rn'].dropna()) - {'nan'}

    bell_path = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/complist.txt')
    cas_pattern = re.compile(r'^\d+-\d{2}-\d$')
    bell_cas_set = set()
    with open(bell_path) as f:
        next(f)
        for line in f:
            for p in line.split():
                if cas_pattern.match(p):
                    bell_cas_set.add(p); break
    print(f"  Our PySCF DB:    {len(our_cas_set):,}")
    print(f"  Bell DMol3 DB:   {len(bell_cas_set):,}")

    # ----- 4. Tm, ΔHfus -----
    print("\n[3/8] Tm + ΔHfus availability ...")
    mp_path = ROOT / 'refit_data/meltingpoint_Hfus/melting_point_hfus_all.csv'
    mp = pd.read_csv(mp_path, low_memory=False)
    print(f"  MP/Hfus rows:    {len(mp):,}  cols={list(mp.columns)}")
    mp['cas_fmt'] = mp['CASRN'].apply(fmt_cas)

    mp_lookup = {}
    for cas, grp in mp.groupby('cas_fmt'):
        tm = grp['Tm_K'].dropna()
        hf = grp['Hfus_kJ_per_mol'].dropna()
        if len(tm) and len(hf):
            mp_lookup[cas] = {'Tm_K': float(tm.median()),
                              'Hfus_kJ_mol': float(hf.median()),
                              'n_Tm': int(len(tm)), 'n_Hfus': int(len(hf))}
    print(f"  Compounds with both Tm + ΔHfus: {len(mp_lookup):,}")
    thermo_cas_set = set(mp_lookup.keys())

    # ----- 5. Filters -----
    print("\n[4/8] Applying SLE filters ...")
    n_total = len(sle)
    print(f"  Total SLE: {n_total:,}")
    mask_our   = sle['CAS_solute'].isin(our_cas_set)   & sle['CAS_solvent'].isin(our_cas_set)
    mask_bell  = sle['CAS_solute'].isin(bell_cas_set)  & sle['CAS_solvent'].isin(bell_cas_set)
    mask_thermo = sle['CAS_solute'].isin(thermo_cas_set)
    print(f"  Both in Our PySCF DB:           {int(mask_our.sum()):,}")
    print(f"  Both in Bell DMol3 DB:          {int(mask_bell.sum()):,}")
    print(f"  Solute has Tm + ΔHfus:          {int(mask_thermo.sum()):,}")
    mask_all = mask_our & mask_bell & mask_thermo
    print(f"  All three:                      {int(mask_all.sum()):,}")

    sle_fair = sle[mask_all].copy()
    sle_fair = sle_fair[sle_fair['X1'].between(1e-6, 0.9999)
                        & sle_fair['T_K'].between(200, 500)]
    print(f"  + X1 ∈ (0,1) + T ∈ [200,500]:   {len(sle_fair):,}")

    # ----- 6. Solute stats -----
    print("\n[5/8] Solute-level statistics ...")
    solute_stats = (sle_fair.groupby('CAS_solute')
                    .agg(n_records=('CAS_solvent', 'count'),
                         n_solvents=('CAS_solvent', 'nunique'),
                         T_min=('T_K', 'min'), T_max=('T_K', 'max'))
                    .reset_index())

    mlu = master_ok.set_index('cas_rn')
    solute_stats['formula'] = solute_stats['CAS_solute'].map(
        lambda c: mlu.loc[c, 'molecular_formula'] if c in mlu.index else '?')
    solute_stats['mw'] = solute_stats['CAS_solute'].map(
        lambda c: float(mlu.loc[c, 'molecular_mass']) if c in mlu.index else None)
    solute_stats['Tm_K']  = solute_stats['CAS_solute'].map(lambda c: mp_lookup.get(c, {}).get('Tm_K'))
    solute_stats['Hfus_kJ_mol'] = solute_stats['CAS_solute'].map(lambda c: mp_lookup.get(c, {}).get('Hfus_kJ_mol'))
    solute_stats = solute_stats.sort_values('n_records', ascending=False)

    # Name lookup from SLE Component1 field
    name_lookup = (sle_fair.dropna(subset=['CAS_solute', 'Component1'])
                   .drop_duplicates('CAS_solute').set_index('CAS_solute')['Component1'])
    solute_stats['name'] = solute_stats['CAS_solute'].map(name_lookup)

    print(f"  Unique solutes: {len(solute_stats):,}")
    print(f"\n  Top 50 most-measured solutes:")
    print(f"  {'Rk':>3}  {'CAS':>11}  {'Name':<28}  {'Formula':<10}  {'MW':>6}  {'Tm(K)':>6}  {'Hfus':>5}  {'n':>4}  {'#solv':>5}")
    for i, (_, r) in enumerate(solute_stats.head(50).iterrows()):
        name = (str(r['name'])[:27] if pd.notna(r['name']) else '?')
        formula = (str(r['formula'])[:9] if pd.notna(r['formula']) else '?')
        mw = f"{r['mw']:.1f}" if pd.notna(r['mw']) else '-'
        tm = f"{r['Tm_K']:.1f}" if pd.notna(r['Tm_K']) else '-'
        hf = f"{r['Hfus_kJ_mol']:.1f}" if pd.notna(r['Hfus_kJ_mol']) else '-'
        print(f"  {i+1:>3}  {r['CAS_solute']:>11}  {name:<28}  {formula:<10}  {mw:>6}  {tm:>6}  {hf:>5}  {int(r['n_records']):>4}  {int(r['n_solvents']):>5}")

    # ----- 7. Diverse solute candidates -----
    print("\n[6/8] Diverse solute candidates ...")
    solute_candidates = {
        # Pharma
        '103-90-2': ('paracetamol (acetaminophen)', 'Pharma'),
        '50-78-2':  ('aspirin', 'Pharma'),
        '58-08-2':  ('caffeine', 'Pharma'),
        '69-72-7':  ('salicylic acid', 'Pharma'),
        # PAH benchmarks
        '91-20-3':  ('naphthalene', 'PAH'),
        '120-12-7': ('anthracene', 'PAH'),
        '85-01-8':  ('phenanthrene', 'PAH'),
        '92-52-4':  ('biphenyl', 'PAH'),
        '208-96-8': ('acenaphthylene', 'PAH'),
        '83-32-9':  ('acenaphthene', 'PAH'),
        # Acids
        '65-85-0':  ('benzoic acid', 'Acid'),
        '124-04-9': ('adipic acid', 'Acid'),
        '110-15-6': ('succinic acid', 'Acid'),
        '50-21-5':  ('lactic acid', 'Acid'),
        '79-09-4':  ('propionic acid', 'Acid'),
        # Other
        '57-13-6':  ('urea', 'Other'),
        '56-40-6':  ('glycine', 'Amino acid'),
        '108-95-2': ('phenol', 'Phenol'),
    }

    print(f"\n  {'CAS':>11}  {'Name':<28}  {'Family':<10}  {'n':>4}  {'#solv':>5}  {'Tm(K)':>6}  {'Hfus':>5}  Status")
    candidates_available = {}
    for cas, (name, family) in solute_candidates.items():
        row = solute_stats[solute_stats['CAS_solute'] == cas]
        in_thermo = cas in mp_lookup
        in_our = cas in our_cas_set
        in_bell = cas in bell_cas_set
        if len(row) and in_thermo:
            r = row.iloc[0]
            nr, ns = int(r['n_records']), int(r['n_solvents'])
            tm = mp_lookup[cas]['Tm_K']; hf = mp_lookup[cas]['Hfus_kJ_mol']
            print(f"  {cas:>11}  {name:<28}  {family:<10}  {nr:>4}  {ns:>5}  {tm:>6.1f}  {hf:>5.1f}  ✅")
            candidates_available[cas] = {'name': name, 'family': family,
                                         'n_records': nr, 'n_solvents': ns,
                                         'Tm_K': tm, 'Hfus_kJ_mol': hf}
        else:
            reasons = []
            if not in_our:    reasons.append('no PySCF σ')
            if not in_bell:   reasons.append('no Bell σ')
            if not in_thermo: reasons.append('no Tm/Hfus')
            if not len(row):  reasons.append('no SLE rec')
            print(f"  {cas:>11}  {name:<28}  {family:<10}  ❌ {', '.join(reasons) or '-'}")

    # ----- 8. Paracetamol detail -----
    print("\n[7/8] Paracetamol detail (CAS 103-90-2) ...")
    para = sle_fair[sle_fair['CAS_solute'] == '103-90-2']
    if len(para):
        print(f"  Records: {len(para):,}")
        solv_counts = (para.groupby('CAS_solvent')
                       .agg(n=('T_K','count'), T_min=('T_K','min'), T_max=('T_K','max'),
                            X1_min=('X1','min'), X1_max=('X1','max'))
                       .reset_index().sort_values('n', ascending=False))
        solv_name = (sle_fair.dropna(subset=['CAS_solvent','Component2'])
                     .drop_duplicates('CAS_solvent').set_index('CAS_solvent')['Component2'])
        solv_counts['name'] = solv_counts['CAS_solvent'].map(solv_name)
        print(f"\n  Top 15 paracetamol solvents:")
        print(f"  {'CAS':>11}  {'Name':<22}  {'n':>4}  {'T_range_K':>13}  {'X1_range':>14}")
        for _, r in solv_counts.head(15).iterrows():
            n = (str(r['name'])[:21] if pd.notna(r['name']) else '?')
            print(f"  {r['CAS_solvent']:>11}  {n:<22}  {int(r['n']):>4}  "
                  f"{r['T_min']:5.0f}-{r['T_max']:5.0f}  "
                  f"{r['X1_min']:.3f}-{r['X1_max']:.3f}")
    else:
        print("  ⚠️ paracetamol not in fair-comparison set")

    # ----- 9. Save -----
    print("\n[8/8] Saving outputs ...")
    OUT = ROOT / 'refit_data/sle_evaluation'
    sle_fair.to_parquet(OUT / 'sle_fair_filtered.parquet', index=False)
    solute_stats.to_csv(OUT / 'sle_solutes.csv', index=False)
    with open(OUT / 'mp_hfus_lookup.json', 'w') as f:
        json.dump(mp_lookup, f, indent=2)

    summary = {
        'total_nist_sle': int(n_total),
        'filter_chain': {
            'total': int(n_total),
            'both_in_our_pyscf': int(mask_our.sum()),
            'both_in_bell_dmol3': int(mask_bell.sum()),
            'solute_has_Tm_Hfus': int(mask_thermo.sum()),
            'all_three': int(mask_all.sum()),
            'final_after_X1_and_T': int(len(sle_fair)),
        },
        'unique_solutes': int(len(solute_stats)),
        'top30_solutes': solute_stats.head(30).to_dict('records'),
        'candidates_available': candidates_available,
    }
    with open(OUT / 'sle_data_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    for p in ['sle_fair_filtered.parquet','sle_solutes.csv','mp_hfus_lookup.json','sle_data_summary.json']:
        print(f"  {OUT / p}")

    print("\n" + "=" * 70)
    print("✅ Phase C-5 Step 5a COMPLETE")
    print("=" * 70)
    print(f"   {len(sle_fair):,} fair-comparison SLE records, {len(solute_stats):,} solutes")
    print(f"   {len(candidates_available)}/{len(solute_candidates)} representative solutes available")
