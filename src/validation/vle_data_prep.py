"""Phase C-4 Step 4a: NIST VLE data analysis + filtering.

Identifies VLE records where:
  - both compounds have our PySCF σ-profile
  - both compounds have Bell DMol3 σ-profile
  - both compounds have a Wagner25 P_sat correlation
  - T in [273, 473] K
"""
import json, re
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
OUT  = ROOT / 'refit_data/vle_evaluation'


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Phase C-4 Step 4a: VLE data analysis")
    print("=" * 70)

    # ----- 1. Load NIST VLE -----
    print("\n[1/6] Load NIST VLE ...")
    vle = pd.read_csv(ROOT / 'refit_data/vle/vle_binary_all.csv', low_memory=False)
    print(f"  records: {len(vle):,}")
    print(f"  columns: {list(vle.columns)}")

    # ----- 2. Identify type (Iso-T vs Iso-P) -----
    print("\n[2/6] Data type detection ...")
    print(f"  T_K range:   {vle['T_K'].min():.1f} - {vle['T_K'].max():.1f}")
    print(f"  P_kPa range: {vle['P_kPa'].min():.1f} - {vle['P_kPa'].max():.1f}")

    # idVLEType breakdown (from NIST: 11/12 = isobaric TPxy, 21/22 = isothermal etc.)
    if 'idVLEType' in vle.columns:
        print(f"\n  idVLEType distribution:")
        for tid, n in vle['idVLEType'].value_counts().items():
            print(f"    idVLEType={tid}: {n:,}")

    # Sample a few set_ids to see if T or P varies
    print("\n  Sample sets (first 5):")
    for sid in vle['set_id'].dropna().drop_duplicates().head(5):
        sub = vle[vle['set_id'] == sid]
        n = len(sub)
        if n < 2: continue
        Tstd = float(sub['T_K'].std() or 0)
        Pstd = float(sub['P_kPa'].std() or 0)
        kind = 'Iso-T' if Tstd < 1.0 else ('Iso-P' if Pstd < 5.0 else 'TP-varied')
        print(f"    set {int(sid)}: n={n:>3}  T_std={Tstd:.2f}  P_std={Pstd:.2f}  → {kind}")

    # ----- 3. Reference compound sets -----
    print("\n[3/6] Reference compound sets ...")
    master = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    master_ok = master[master.sigma_status == 'ok']
    master_cas_set = set(master_ok['cas_rn'].dropna().astype(str))
    print(f"  our PySCF (sigma_ok):     {len(master_cas_set):,}")

    bell_path = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/complist.txt')
    cas_pat = re.compile(r'^\d+-\d{2}-\d$')
    bell_cas_set = set()
    with open(bell_path) as f:
        next(f)  # header
        for line in f:
            parts = line.split()
            for p in parts:
                if cas_pat.match(p):
                    bell_cas_set.add(p); break
    print(f"  Bell DMol3 (UD):          {len(bell_cas_set):,}")

    vp = pd.read_csv(ROOT / 'refit_data/vaporpressure/vapor_pressure_all.csv', low_memory=False)
    def cas_to_hyphen(c):
        s = str(int(c)) if pd.notna(c) else ''
        if len(s) < 4: return None
        return f"{s[:-3]}-{s[-3:-1]}-{s[-1]}"
    vp['CAS_fmt'] = vp['CASRN'].apply(cas_to_hyphen)
    vp_cas_set = set(vp['CAS_fmt'].dropna())
    # Restrict to Wagner25 (most common, well-defined formula)
    vp_wagner = vp[vp['MODEL'] == 'Wagner25']
    vp_wagner_set = set(vp_wagner['CAS_fmt'].dropna())
    print(f"  Wagner25 P_sat:           {len(vp_wagner_set):,}  (out of {len(vp_cas_set):,} total VP entries)")

    # ----- 4. Filter VLE -----
    print("\n[4/6] Filter NIST VLE ...")
    def fmt_cas(v):
        if pd.isna(v): return None
        s = str(v).strip()
        if '-' in s: return s
        if len(s) >= 5: return f"{s[:-3]}-{s[-3:-1]}-{s[-1]}"
        return None
    vle['CAS1_fmt'] = vle['CASRN1'].apply(fmt_cas)
    vle['CAS2_fmt'] = vle['CASRN2'].apply(fmt_cas)

    mask_our   = vle['CAS1_fmt'].isin(master_cas_set)   & vle['CAS2_fmt'].isin(master_cas_set)
    mask_bell  = vle['CAS1_fmt'].isin(bell_cas_set)     & vle['CAS2_fmt'].isin(bell_cas_set)
    mask_vp25  = vle['CAS1_fmt'].isin(vp_wagner_set)    & vle['CAS2_fmt'].isin(vp_wagner_set)
    print(f"  Total VLE records:                     {len(vle):,}")
    print(f"  Both in Our PySCF:                     {int(mask_our.sum()):,}")
    print(f"  Both in Bell DMol3:                    {int(mask_bell.sum()):,}")
    print(f"  Both have Wagner25 P_sat:              {int(mask_vp25.sum()):,}")
    print(f"  All three (fair-comparison eligible):  {int((mask_our & mask_bell & mask_vp25).sum()):,}")

    vle_fair = vle[mask_our & mask_bell & mask_vp25].copy()
    mask_T  = (vle_fair['T_K'] >= 273) & (vle_fair['T_K'] <= 473)
    mask_xy = (vle_fair['X1'].notna() & vle_fair['Y1'].notna() & vle_fair['P_kPa'].notna())
    vle_fair = vle_fair[mask_T & mask_xy]
    print(f"  + T ∈ [273,473] K + X1/Y1/P present:   {len(vle_fair):,}")

    # ----- 5. Pair stats -----
    print("\n[5/6] Pair statistics ...")
    vle_pairs = (vle_fair.groupby(['CAS1_fmt','CAS2_fmt','Component1','Component2'])
                 .agg(n=('T_K','count'),
                      T_min=('T_K','min'), T_max=('T_K','max'),
                      P_min=('P_kPa','min'), P_max=('P_kPa','max'),
                      n_sets=('set_id', lambda x: x.nunique()))
                 .reset_index().sort_values('n', ascending=False))
    print(f"  Unique fair-comparison pairs: {len(vle_pairs):,}")

    print(f"\nTop 30 most-measured pairs:")
    print(vle_pairs.head(30)[['Component1','Component2','n','n_sets',
                              'T_min','T_max','P_min','P_max']].to_string(index=False, max_colwidth=24))

    # ----- 6. Representative systems availability -----
    print("\n[6/6] Representative systems availability ...")
    representatives = {
        'Type_I_no_HB (alkane-aromatic / alkane-alkane)': [
            ('71-43-2',  '110-82-7', 'benzene + cyclohexane'),
            ('142-82-5', '108-88-3', 'n-heptane + toluene'),
        ],
        'Type_II_single_HB (alcohol-alkane / ketone-alkane)': [
            ('64-17-5',  '110-82-7', 'ethanol + cyclohexane'),
            ('67-64-1',  '110-54-3', 'acetone + n-hexane'),
        ],
        'Type_III_mutual_HB (alcohol-water)': [
            ('64-17-5',  '7732-18-5', 'ethanol + water'),
            ('67-56-1',  '7732-18-5', 'methanol + water'),
        ],
        'Pharma_relevant (acetone-water, IPA-water)': [
            ('67-64-1',  '7732-18-5', 'acetone + water'),
            ('67-63-0',  '7732-18-5', '2-propanol + water'),
        ],
    }
    available_reps = {}
    for cat, sysz in representatives.items():
        print(f"\n  {cat}:")
        available_reps[cat] = []
        for cas1, cas2, name in sysz:
            m1 = ((vle_fair['CAS1_fmt'] == cas1) & (vle_fair['CAS2_fmt'] == cas2))
            m2 = ((vle_fair['CAS1_fmt'] == cas2) & (vle_fair['CAS2_fmt'] == cas1))
            sub = vle_fair[m1 | m2]
            n = len(sub)
            if n:
                ns = sub['set_id'].nunique()
                tmn, tmx = sub['T_K'].min(), sub['T_K'].max()
                pmn, pmx = sub['P_kPa'].min(), sub['P_kPa'].max()
                print(f"    ✅ {name:<35} n={n:>4}  sets={ns:>2}  T={tmn:.0f}-{tmx:.0f}K  P={pmn:.0f}-{pmx:.0f}kPa")
                available_reps[cat].append({
                    'cas1': cas1, 'cas2': cas2, 'name': name,
                    'n_records': int(n), 'n_sets': int(ns),
                    'T_range_K': [float(tmn), float(tmx)],
                    'P_range_kPa': [float(pmn), float(pmx)],
                })
            else:
                print(f"    ❌ {name:<35} not in fair set")

    # Save
    vle_fair.to_parquet(OUT / 'vle_fair_filtered.parquet', index=False)
    vle_pairs.to_csv(OUT / 'vle_fair_pairs.csv', index=False)

    summary = {
        'total_nist_vle': int(len(vle)),
        'filter_chain': {
            'total':                    int(len(vle)),
            'both_in_our_pyscf':        int(mask_our.sum()),
            'both_in_bell_dmol3':       int(mask_bell.sum()),
            'both_have_wagner25':       int(mask_vp25.sum()),
            'all_three_combined':       int((mask_our & mask_bell & mask_vp25).sum()),
            'final_after_T_and_xy':     int(len(vle_fair)),
        },
        'unique_pairs_fair':            int(len(vle_pairs)),
        'representative_systems':       available_reps,
    }
    with open(OUT / 'vle_data_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"✅ Phase C-4 Step 4a COMPLETE")
    print(f"   {len(vle_fair):,} fair-comparison VLE records, {len(vle_pairs):,} pairs")
    print("=" * 70)
    print(f"\nSaved:")
    print(f"  refit_data/vle_evaluation/vle_fair_filtered.parquet")
    print(f"  refit_data/vle_evaluation/vle_fair_pairs.csv")
    print(f"  refit_data/vle_evaluation/vle_data_summary.json")
