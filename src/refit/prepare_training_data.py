"""Phase C-3a: Data cleaning + train/test split for COSMO-SAC refit.

Inputs:
  refit_data/baseline/baseline_predictions_chno.parquet (35,230 records, CHNO-only)
  refit_data/master_index.parquet (for formula-based HB classification)

Steps:
  1. Drop CO2 (CID 280) — supercritical, scope out.
  2. Filter γ ∈ [1e-3, 1e4], T ∈ [273, 373] K, drop NaN residual.
  3. HB-class each compound by formula (NHB / OH / OT).
  4. Pair-level 70/30 split (seed=42, no leakage).
  5. Build three Hsieh-sequential subsets from the TRAINING set:
       NO_HB  (both NHB)   → fit A_ES, B_ES
       HB_OH  (any OH)     → fit c_OH_OH, c_OH_OT
       HB_OT  (any OT, no OH) → fit c_OT_OT

Outputs (refit_data/training/):
  training_set.parquet, test_set.parquet,
  subset_no_hb.parquet, subset_hb_oh.parquet, subset_hb_ot.parquet,
  split_summary.txt
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SEED = 42


if __name__ == "__main__":
    np.random.seed(SEED)

    print("=" * 70)
    print("Phase C-3a: Data Cleaning + Train/Test Split")
    print("=" * 70)

    # ----- 1. Load -----
    print("\n[1/7] Loading baseline CHNO data ...")
    df = pd.read_parquet(ROOT / 'refit_data/baseline/baseline_predictions_chno.parquet')
    print(f"  initial CHNO records: {len(df):,}")
    print(f"  unique pairs: {df.groupby(['cid1','cid2']).ngroups:,}")

    # ----- 2. master lookup -----
    print("\n[2/7] Master index lookup for HB classification ...")
    master = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    master_ok = master[master.sigma_status == 'ok'].copy()
    formula_by_cid = master_ok.set_index('cid')['molecular_formula'].to_dict()
    print(f"  formula map: {len(formula_by_cid):,} compounds")

    # ----- 3. Cleaning filters -----
    print("\n[3/7] Cleaning filters ...")
    n_before = len(df)
    CO2_CID = 280

    mask_co2 = (df['cid1'] == CO2_CID) | (df['cid2'] == CO2_CID)
    n_co2 = int(mask_co2.sum())
    df = df[~mask_co2].copy()
    print(f"  - CO2 (CID=280): {n_co2:,}  → {len(df):,}")

    mask_g = (df['gamma_inf_exp'] >= 1e-3) & (df['gamma_inf_exp'] <= 1e4)
    n_g = int((~mask_g).sum())
    df = df[mask_g].copy()
    print(f"  - γ_exp ∉ [1e-3,1e4]: {n_g:,}  → {len(df):,}")

    mask_T = (df['T_K'] >= 273.15) & (df['T_K'] <= 373.15)
    n_T = int((~mask_T).sum())
    df = df[mask_T].copy()
    print(f"  - T ∉ [273,373]: {n_T:,}  → {len(df):,}")

    mask_nan = df['gamma_inf_pred'].notna() & df['ln_gamma_pred'].notna() & df['residual'].notna()
    n_nan = int((~mask_nan).sum())
    df = df[mask_nan].copy()
    print(f"  - NaN preds/residuals: {n_nan:,}  → {len(df):,}")

    n_clean = len(df)
    print(f"\n  cleaned records: {n_clean:,}  ({100*n_clean/n_before:.1f}% retained)")

    # ----- 4. HB class per compound -----
    print("\n[4/7] HB classification ...")

    def hb_class(formula: str) -> str:
        """Per-compound HB class by formula heuristic (Hsieh 2010 sequential strategy).
           NHB = no O/N/F; OH = has O (HB-donor/acceptor); OT = has N/F but no O."""
        if not isinstance(formula, str): return 'NHB'
        f = formula.upper()
        has_O = 'O' in f
        has_N = 'N' in f
        has_F = 'F' in f and not ('FE' in f or 'FR' in f)  # rule out Fe, Fr (none in our set anyway)
        if has_O: return 'OH'
        if has_N or has_F: return 'OT'
        return 'NHB'

    df['formula1'] = df['cid1'].map(formula_by_cid)
    df['formula2'] = df['cid2'].map(formula_by_cid)
    df['hb1'] = df['formula1'].apply(hb_class)
    df['hb2'] = df['formula2'].apply(hb_class)

    def system_class(row):
        s = {row['hb1'], row['hb2']}
        if 'OH' in s:  return 'HB_OH'
        if 'OT' in s:  return 'HB_OT'
        return 'NO_HB'

    df['system_class'] = df.apply(system_class, axis=1)
    print(f"  system_class:")
    for cls, c in df['system_class'].value_counts().items():
        print(f"    {cls}: {c:,}  ({100*c/len(df):.1f}%)")

    # ----- 5. Pair-level 70/30 split -----
    print("\n[5/7] Pair-level 70/30 split (seed=42) ...")
    df['pair_key'] = df.apply(lambda r: tuple(sorted([int(r['cid1']), int(r['cid2'])])), axis=1)
    pairs = list(df['pair_key'].unique())
    print(f"  unique pairs: {len(pairs):,}")
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(pairs))
    n_train = int(0.7 * len(pairs))
    train_pairs = set(pairs[i] for i in perm[:n_train])
    test_pairs  = set(pairs[i] for i in perm[n_train:])
    print(f"  train pairs: {len(train_pairs):,}  ({100*len(train_pairs)/len(pairs):.1f}%)")
    print(f"  test pairs:  {len(test_pairs):,}  ({100*len(test_pairs)/len(pairs):.1f}%)")
    assert not (train_pairs & test_pairs), 'leakage!'

    df['split'] = df['pair_key'].apply(lambda p: 'train' if p in train_pairs else 'test')
    train_df = df[df.split == 'train'].copy()
    test_df  = df[df.split == 'test'].copy()
    print(f"  train records: {len(train_df):,}")
    print(f"  test  records: {len(test_df):,}")

    print(f"\n  train system_class:")
    for cls, c in train_df['system_class'].value_counts().items(): print(f"    {cls}: {c:,}")
    print(f"  test system_class:")
    for cls, c in test_df['system_class'].value_counts().items(): print(f"    {cls}: {c:,}")

    # ----- 6. Sequential subsets from training -----
    print("\n[6/7] Hsieh sequential subsets (training only) ...")
    subset_NHB = train_df[train_df.system_class == 'NO_HB'].copy()
    subset_OH  = train_df[train_df.system_class == 'HB_OH'].copy()
    subset_OT  = train_df[train_df.system_class == 'HB_OT'].copy()
    print(f"  NO_HB (A_ES, B_ES):       n={len(subset_NHB):,}  pairs={subset_NHB.groupby('pair_key').ngroups:,}")
    print(f"  HB_OH (c_OH_OH, c_OH_OT): n={len(subset_OH):,}  pairs={subset_OH.groupby('pair_key').ngroups:,}")
    print(f"  HB_OT (c_OT_OT):          n={len(subset_OT):,}  pairs={subset_OT.groupby('pair_key').ngroups:,}")

    # ----- 7. Save -----
    print("\n[7/7] Saving ...")
    OUT = ROOT / 'refit_data/training'
    train_df.to_parquet(OUT / 'training_set.parquet', index=False)
    test_df.to_parquet(OUT / 'test_set.parquet', index=False)
    subset_NHB.to_parquet(OUT / 'subset_no_hb.parquet', index=False)
    subset_OH.to_parquet(OUT / 'subset_hb_oh.parquet', index=False)
    subset_OT.to_parquet(OUT / 'subset_hb_ot.parquet', index=False)

    train_rmse = float(np.sqrt(np.mean(train_df['residual']**2)))
    test_rmse  = float(np.sqrt(np.mean(test_df['residual']**2)))

    lines = [
        "Phase C-3a: Train/Test Split Summary",
        "=" * 60, "",
        f"Random seed: {SEED}", "",
        "Cleaning:",
        f"  initial CHNO records:     {n_before:,}",
        f"  - CO2:                    {n_co2:,}",
        f"  - γ_exp out of range:     {n_g:,}",
        f"  - T out of range:         {n_T:,}",
        f"  - NaN preds/residuals:    {n_nan:,}",
        f"  cleaned records:          {n_clean:,}",
        "",
        "Train/Test (pair-level, 70/30):",
        f"  unique pairs:             {len(pairs):,}",
        f"  train pairs / records:    {len(train_pairs):,} / {len(train_df):,}",
        f"  test  pairs / records:    {len(test_pairs):,} / {len(test_df):,}",
        "",
        "Hsieh sequential subsets (training):",
        f"  NO_HB:  n={len(subset_NHB):,}  pairs={subset_NHB.groupby('pair_key').ngroups:,}",
        f"  HB_OH:  n={len(subset_OH):,}  pairs={subset_OH.groupby('pair_key').ngroups:,}",
        f"  HB_OT:  n={len(subset_OT):,}  pairs={subset_OT.groupby('pair_key').ngroups:,}",
        "",
        "Baseline RMSE (default Hsieh params, no refit):",
        f"  train: {train_rmse:.4f} ln γ∞",
        f"  test:  {test_rmse:.4f} ln γ∞",
    ]
    (OUT / 'split_summary.txt').write_text('\n'.join(lines) + '\n')
    print(f"  -> {OUT}/split_summary.txt")

    print("\n" + "=" * 70)
    print(f"✅ Phase C-3a COMPLETE  train RMSE={train_rmse:.4f}  test RMSE={test_rmse:.4f}")
    print("=" * 70)
