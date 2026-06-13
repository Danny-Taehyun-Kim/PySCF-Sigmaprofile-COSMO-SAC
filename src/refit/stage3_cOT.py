"""Phase C-3b Stage 3: Refit c_OT_OT on HB_OT training subset.

Stage 1 (A_ES, B_ES) + Stage 2 (c_OH_OH, c_OH_OT) parameters locked.
NLLS soft_l1 on 3,143 records, single parameter c_OT_OT.

Also emits sequential_final_params.json — unified 5-param refit result.
"""
import sys, time, json
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/build')
import cCOSMO
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SIGMA_DIR = ROOT / 'sigma_profiles' / 'main'

# Load Stage 1 + Stage 2 params


if __name__ == "__main__":
    with open(ROOT / 'refit_data/refit_results/stage1_params.json') as f: stage1 = json.load(f)
    with open(ROOT / 'refit_data/refit_results/stage2_params.json') as f: stage2 = json.load(f)
    A_ES_FIT    = float(stage1['fitted']['A_ES'])
    B_ES_FIT    = float(stage1['fitted']['B_ES'])
    C_OH_OH_FIT = float(stage2['fitted']['c_OH_OH'])
    C_OH_OT_FIT = float(stage2['fitted']['c_OH_OT'])

    DEFAULT_AES, DEFAULT_BES = 6525.69, 1.4859e8
    DEFAULT_C_OH_OH, DEFAULT_C_OH_OT = 4013.78, 3016.43
    DEFAULT_C_OT_OT = 932.31    # Stage 3 fit target

    X_DIL = 1e-6

    print("=" * 70)
    print("Phase C-3b Stage 3: Refit c_OT_OT on HB_OT subset")
    print("=" * 70)
    print(f"\nLocked from Stage 1+2:")
    print(f"  A_ES    = {A_ES_FIT:.2f}")
    print(f"  B_ES    = {B_ES_FIT:.4e}")
    print(f"  c_OH_OH = {C_OH_OH_FIT:.2f}")
    print(f"  c_OH_OT = {C_OH_OT_FIT:.2f}")
    print(f"\nTo fit: c_OT_OT (start {DEFAULT_C_OT_OT})")

    # ----- 1. Load HB_OT training -----
    print("\n[1/6] Loading HB_OT training subset ...")
    train = pd.read_parquet(ROOT / 'refit_data/training/subset_hb_ot.parquet')
    train['pair_key'] = train.apply(
        lambda r: (int(min(r['cid1'], r['cid2'])), int(max(r['cid1'], r['cid2']))), axis=1)
    print(f"  records: {len(train):,}")
    print(f"  pairs:   {train['pair_key'].nunique():,}")
    print(f"  T range: {train['T_K'].min():.1f}-{train['T_K'].max():.1f} K")
    print(f"  γ_exp:   {train['gamma_inf_exp'].min():.3f}-{train['gamma_inf_exp'].max():.2f}")

    T_arr     = train['T_K'].values.astype(float)
    ln_g_exp  = train['ln_gamma_exp'].values.astype(float)
    cid1_arr  = train['cid1'].values.astype(int)
    cid2_arr  = train['cid2'].values.astype(int)
    which_arr = train['which'].astype(str).values
    n         = len(train)
    solute_first_arr = np.array([w.startswith('gamma1') or w == 'gamma_inf' for w in which_arr])

    # ----- 2. Load σ-profiles -----
    print("\n[2/6] Loading σ-profiles ...")
    unique_cids = sorted(set(cid1_arr.tolist()) | set(cid2_arr.tolist()))
    db = cCOSMO.DirectImport()
    loaded = 0
    for cid in unique_cids:
        p = SIGMA_DIR / f"{cid}.sigma"
        if p.exists():
            try: db.add_profile(str(cid), str(SIGMA_DIR)); loaded += 1
            except Exception as e: print(f"  load fail CID={cid}: {e}")
    print(f"  loaded {loaded}/{len(unique_cids)} σ-profiles")

    # ----- 3. Cache COSMO3 instances -----
    print("\n[3/6] Pre-caching COSMO3 instances ...")
    unique_pairs = train[['cid1','cid2']].drop_duplicates().values
    cache = {}
    t0 = time.time()
    for c1, c2 in unique_pairs:
        key = (int(c1), int(c2))
        if key not in cache:
            try: cache[key] = cCOSMO.COSMO3([str(c1), str(c2)], db)
            except Exception as e: print(f"  cosmo3 fail ({c1},{c2}): {e}")
    print(f"  cached {len(cache):,} pair instances in {time.time()-t0:.1f}s")
    cosmo_per_record = [cache.get((int(cid1_arr[i]), int(cid2_arr[i]))) for i in range(n)]

    # ----- 4. Residual function -----
    print("\n[4/6] Residual function setup ...")

    def set_params_all(c_OT_OT):
        for cosmo in cache.values():
            c = cosmo.get_mutable_COSMO_constants()
            c.A_ES = A_ES_FIT
            c.B_ES = B_ES_FIT
            c.c_OH_OH = C_OH_OH_FIT
            c.c_OH_OT = C_OH_OT_FIT
            c.c_OT_OT = c_OT_OT


    def compute_pred(c_OT_OT):
        set_params_all(c_OT_OT)
        pred = np.empty(n)
        for i in range(n):
            cosmo = cosmo_per_record[i]
            if cosmo is None: pred[i] = np.nan; continue
            T = T_arr[i]
            try:
                if solute_first_arr[i]:
                    pred[i] = cosmo.get_lngamma(T, np.array([X_DIL, 1.0 - X_DIL]))[0]
                else:
                    pred[i] = cosmo.get_lngamma(T, np.array([1.0 - X_DIL, X_DIL]))[1]
            except Exception:
                pred[i] = np.nan
        return pred


    def residual(params):
        pred = compute_pred(float(params[0]))
        r = pred - ln_g_exp
        return np.where(np.isfinite(r), r, 100.0)


    # Sanity @ default
    print(f"\n  sanity @ (S1+S2 locked) + (c_OT_OT default {DEFAULT_C_OT_OT}) ...")
    t0 = time.time()
    r0 = residual([DEFAULT_C_OT_OT])
    t_eval = time.time() - t0
    rmse_def = float(np.sqrt(np.mean(r0**2)))
    mae_def  = float(np.mean(np.abs(r0)))
    bias_def = float(np.mean(r0))
    print(f"    eval time: {t_eval:.1f}s for {n:,} records ({n/t_eval:.0f}/s)")
    print(f"    RMSE = {rmse_def:.4f}   (orig HB_OT baseline: 0.706)")
    print(f"    MAE  = {mae_def:.4f}")
    print(f"    BIAS = {bias_def:+.4f}   (orig: -0.286)")

    # ----- 5. NLLS -----
    print("\n[5/6] NLLS (soft_l1, f_scale=0.5) ...")
    t0 = time.time()
    result = least_squares(
        residual,
        x0=[DEFAULT_C_OT_OT],
        bounds=([10.0], [20000.0]),
        loss='soft_l1', f_scale=0.5, method='trf',
        verbose=2, max_nfev=30, diff_step=1e-3,
    )
    elapsed = time.time() - t0
    c_OT_OT_fit = float(result.x[0])
    print(f"\n  done in {elapsed/60:.1f} min  nfev={result.nfev}  status={result.status}")
    print(f"  msg: {result.message}")
    print(f"  fitted: c_OT_OT = {c_OT_OT_fit:.2f}  (default {DEFAULT_C_OT_OT}, ratio {c_OT_OT_fit/DEFAULT_C_OT_OT:.3f})")

    # ----- 6. Final eval + save -----
    print("\n[6/6] Final eval + save ...")
    r_fit = residual([c_OT_OT_fit])
    rmse_fit = float(np.sqrt(np.mean(r_fit**2)))
    mae_fit  = float(np.mean(np.abs(r_fit)))
    bias_fit = float(np.mean(r_fit))
    med_fit  = float(np.median(np.abs(r_fit)))

    print(f"\n  after Stage 3 (HB_OT train):")
    print(f"    RMSE = {rmse_fit:.4f}   (pre-S3 {rmse_def:.4f},  baseline 0.706)")
    print(f"    MAE  = {mae_fit:.4f}")
    print(f"    BIAS = {bias_fit:+.4f}   (pre-S3 {bias_def:+.4f},  baseline -0.286)")
    print(f"    Median|Δ| = {med_fit:.4f}")
    print(f"    improvement vs pre-S3:    {(rmse_def-rmse_fit)/rmse_def*100:+.1f}%")
    print(f"    improvement vs baseline:  {(0.706-rmse_fit)/0.706*100:+.1f}%")

    train_out = train.copy()
    train_out['ln_gamma_pred_s3'] = compute_pred(c_OT_OT_fit)
    train_out['residual_s3'] = train_out['ln_gamma_pred_s3'] - ln_g_exp
    train_out.to_parquet(ROOT / 'refit_data/refit_results/stage3_predictions.parquet', index=False)

    # Stage 3 params
    params_out = {
        'stage': 'stage3_hb_ot_cOT_OT',
        'method': 'scipy.optimize.least_squares(loss=soft_l1, f_scale=0.5, trf, max_nfev=30)',
        'data': {
            'subset': 'subset_hb_ot (train)',
            'n_records': int(n), 'n_pairs': int(train['pair_key'].nunique()),
            'T_range_K': [float(T_arr.min()), float(T_arr.max())],
        },
        'locked_from_S1S2': {
            'A_ES': A_ES_FIT, 'B_ES': B_ES_FIT,
            'c_OH_OH': C_OH_OH_FIT, 'c_OH_OT': C_OH_OT_FIT,
        },
        'fitted':   {'c_OT_OT': c_OT_OT_fit},
        'defaults': {'c_OT_OT': DEFAULT_C_OT_OT},
        'metrics': {
            'baseline_HB_OT_all_defaults': 0.706,
            'pre_stage3': {'RMSE': rmse_def, 'MAE': mae_def, 'BIAS': bias_def},
            'refit':      {'RMSE': rmse_fit, 'MAE': mae_fit, 'BIAS': bias_fit, 'median_abs': med_fit},
            'improvement_pct_vs_pre_S3': (rmse_def - rmse_fit)/rmse_def*100,
            'improvement_pct_vs_baseline': (0.706 - rmse_fit)/0.706*100,
        },
        'optimization': {
            'status': int(result.status), 'message': str(result.message),
            'nfev': int(result.nfev), 'cost_final': float(result.cost),
            'time_min': elapsed/60.0,
        },
    }
    with open(ROOT / 'refit_data/refit_results/stage3_params.json', 'w') as f:
        json.dump(params_out, f, indent=2)

    # Unified sequential-refit params
    final = {
        'method': 'Hsieh-2010 sequential refit (NLLS soft_l1 on γ∞)',
        'cosmosac_version': 'COSMO3 (Hsieh 2010, 3-profile)',
        'sigma_source': 'PySCF BP86/def2-SVP + COSMO ε=∞ + Klamt cavity (vdw_scale=1.0)',
        'final_params': {
            'A_ES':    A_ES_FIT,
            'B_ES':    B_ES_FIT,
            'c_OH_OH': C_OH_OH_FIT,
            'c_OH_OT': C_OH_OT_FIT,
            'c_OT_OT': c_OT_OT_fit,
        },
        'hsieh_defaults': {
            'A_ES': DEFAULT_AES, 'B_ES': DEFAULT_BES,
            'c_OH_OH': DEFAULT_C_OH_OH, 'c_OH_OT': DEFAULT_C_OH_OT,
            'c_OT_OT': DEFAULT_C_OT_OT,
        },
        'ratios_fit_over_default': {
            'A_ES':    A_ES_FIT / DEFAULT_AES,
            'B_ES':    B_ES_FIT / DEFAULT_BES,
            'c_OH_OH': C_OH_OH_FIT / DEFAULT_C_OH_OH,
            'c_OH_OT': C_OH_OT_FIT / DEFAULT_C_OH_OT,
            'c_OT_OT': c_OT_OT_fit / DEFAULT_C_OT_OT,
        },
        'training_data': {
            'total_records': 24522,
            'no_hb_records':  3261,
            'hb_oh_records': 18118,
            'hb_ot_records':  3143,
            'split_seed': 42,
        },
        'per_stage_RMSE': {
            'stage1_no_hb_baseline': 0.327,
            'stage1_no_hb_refit':    stage1['metrics']['refit']['RMSE'],
            'stage2_hb_oh_baseline': 0.934,
            'stage2_hb_oh_refit':    stage2['metrics']['refit']['RMSE'],
            'stage3_hb_ot_baseline': 0.706,
            'stage3_hb_ot_refit':    rmse_fit,
        },
    }
    with open(ROOT / 'refit_data/refit_results/sequential_final_params.json', 'w') as f:
        json.dump(final, f, indent=2)

    print(f"\nSaved:")
    print(f"  refit_data/refit_results/stage3_params.json")
    print(f"  refit_data/refit_results/stage3_predictions.parquet")
    print(f"  refit_data/refit_results/sequential_final_params.json   ← unified 5-param result")

    print("\n" + "=" * 70)
    print("✅ Sequential refit COMPLETE — all 5 params fit")
    print("=" * 70)
    print(f"\n{'Param':>10}  {'Default':>14}  {'Fitted':>14}  {'Ratio':>8}")
    print("-" * 52)
    for p, dv, fv in [
        ('A_ES',    DEFAULT_AES,     A_ES_FIT),
        ('B_ES',    DEFAULT_BES,     B_ES_FIT),
        ('c_OH_OH', DEFAULT_C_OH_OH, C_OH_OH_FIT),
        ('c_OH_OT', DEFAULT_C_OH_OT, C_OH_OT_FIT),
        ('c_OT_OT', DEFAULT_C_OT_OT, c_OT_OT_fit),
    ]:
        if dv >= 1e6:
            print(f"{p:>10}  {dv:>14.4e}  {fv:>14.4e}  {fv/dv:>8.3f}")
        else:
            print(f"{p:>10}  {dv:>14.2f}  {fv:>14.2f}  {fv/dv:>8.3f}")
