"""Phase C-3b Stage 1: Refit A_ES, B_ES on NO_HB training subset.

NLLS: ln(γ_pred) - ln(γ_exp) on 3,261 records.
Bell Hsieh-2010 defaults as starting point. soft_l1 robust loss to
de-weight remaining outliers.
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

# Hsieh-2010 defaults
DEFAULT_AES = 6525.69
DEFAULT_BES = 1.4859e8
DEFAULT_C_OH_OH = 4013.78
DEFAULT_C_OH_OT = 3016.43
DEFAULT_C_OT_OT = 932.31

X_DIL = 1e-6


if __name__ == "__main__":
    print("=" * 70)
    print("Phase C-3b Stage 1: Refit A_ES, B_ES on NO_HB subset")
    print("=" * 70)

    # ---- 1. load -----
    print("\n[1/6] Loading NO_HB training subset ...")
    train = pd.read_parquet(ROOT / 'refit_data/training/subset_no_hb.parquet')
    # Reconstruct pair_key as hashable tuple (parquet -> ndarray)
    train['pair_key'] = train.apply(lambda r: (int(min(r['cid1'], r['cid2'])),
                                                int(max(r['cid1'], r['cid2']))), axis=1)
    print(f"  records: {len(train):,}")
    print(f"  pairs:   {train['pair_key'].nunique():,}")
    print(f"  T range: {train['T_K'].min():.1f}-{train['T_K'].max():.1f} K")
    print(f"  γ_exp range: {train['gamma_inf_exp'].min():.3f}-{train['gamma_inf_exp'].max():.2f}")

    T_arr      = train['T_K'].values.astype(float)
    ln_g_exp   = train['ln_gamma_exp'].values.astype(float)
    cid1_arr   = train['cid1'].values.astype(int)
    cid2_arr   = train['cid2'].values.astype(int)
    which_arr  = train['which'].astype(str).values
    n          = len(train)

    # 'which_gamma' from NIST is e.g. 'gamma1_inf', 'gamma2_inf', 'gamma_inf'.
    # Use the same convention as baseline_gamma_inf.py.
    solute_first_arr = np.array([
        w.startswith('gamma1') or w == 'gamma_inf' for w in which_arr
    ])

    # ---- 2. load σ-profiles ----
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

    # ---- 3. pre-cache COSMO3 instances ----
    print("\n[3/6] Pre-caching COSMO3 instances ...")
    unique_ordered = train[['cid1','cid2']].drop_duplicates().values
    cache = {}
    t0 = time.time()
    for c1, c2 in unique_ordered:
        key = (int(c1), int(c2))
        if key not in cache:
            cache[key] = cCOSMO.COSMO3([str(c1), str(c2)], db)
    print(f"  cached {len(cache):,} pair instances in {time.time()-t0:.1f}s")

    # Pre-resolve cosmo per record (avoid dict lookup in tight loop)
    cosmo_per_record = [cache[(int(cid1_arr[i]), int(cid2_arr[i]))] for i in range(n)]
    print(f"  per-record COSMO refs ready")

    # ---- 4. residual function ----
    print("\n[4/6] Residual function setup ...")

    def set_params_all(A_ES, B_ES):
        """Update A_ES, B_ES on every cached COSMO instance; keep HB defaults."""
        for cosmo in cache.values():
            c = cosmo.get_mutable_COSMO_constants()
            c.A_ES   = A_ES
            c.B_ES   = B_ES
            c.c_OH_OH = DEFAULT_C_OH_OH
            c.c_OH_OT = DEFAULT_C_OH_OT
            c.c_OT_OT = DEFAULT_C_OT_OT


    def compute_pred_lngamma(A_ES, B_ES):
        set_params_all(A_ES, B_ES)
        pred = np.empty(n)
        for i in range(n):
            cosmo = cosmo_per_record[i]
            T = T_arr[i]
            if solute_first_arr[i]:
                x = np.array([X_DIL, 1.0 - X_DIL])
                pred[i] = cosmo.get_lngamma(T, x)[0]
            else:
                x = np.array([1.0 - X_DIL, X_DIL])
                pred[i] = cosmo.get_lngamma(T, x)[1]
        return pred


    def residual(params):
        A_ES, B_ES = params
        pred = compute_pred_lngamma(A_ES, B_ES)
        r = pred - ln_g_exp
        r = np.where(np.isfinite(r), r, 100.0)
        return r


    # Sanity at defaults
    print(f"\n  sanity @ defaults (A_ES={DEFAULT_AES}, B_ES={DEFAULT_BES:.3e}) ...")
    t0 = time.time()
    r0 = residual([DEFAULT_AES, DEFAULT_BES])
    t_eval = time.time() - t0
    rmse_def = float(np.sqrt(np.mean(r0**2)))
    mae_def  = float(np.mean(np.abs(r0)))
    bias_def = float(np.mean(r0))
    print(f"    eval time: {t_eval:.1f}s for {n:,} records ({n/t_eval:.0f}/s)")
    print(f"    RMSE = {rmse_def:.4f}")
    print(f"    MAE  = {mae_def:.4f}")
    print(f"    BIAS = {bias_def:+.4f}")
    expected_rmse = 0.327
    ok = abs(rmse_def - expected_rmse) < 0.01
    print(f"    match baseline ({expected_rmse:.3f}): {'✅' if ok else '⚠️ '+str(rmse_def-expected_rmse)}")

    # ---- 5. NLLS ----
    print("\n[5/6] Running NLLS (soft_l1, f_scale=0.5) ...")
    t0 = time.time()
    result = least_squares(
        residual,
        x0=[DEFAULT_AES, DEFAULT_BES],
        bounds=([100.0, 1e6], [50000.0, 1e10]),
        loss='soft_l1',
        f_scale=0.5,
        method='trf',
        verbose=2,
        max_nfev=50,
        diff_step=1e-3,
    )
    elapsed = time.time() - t0
    A_fit, B_fit = float(result.x[0]), float(result.x[1])
    print(f"\n  done in {elapsed/60:.1f} min  nfev={result.nfev}  status={result.status}")
    print(f"  msg: {result.message}")
    print(f"\n  fitted:")
    print(f"    A_ES = {A_fit:.2f}    (default {DEFAULT_AES:.2f},  ratio {A_fit/DEFAULT_AES:.3f})")
    print(f"    B_ES = {B_fit:.4e}  (default {DEFAULT_BES:.4e},  ratio {B_fit/DEFAULT_BES:.3f})")

    # ---- 6. final eval + save ----
    print("\n[6/6] Final eval + save ...")
    r_fit = residual([A_fit, B_fit])
    rmse_fit = float(np.sqrt(np.mean(r_fit**2)))
    mae_fit  = float(np.mean(np.abs(r_fit)))
    bias_fit = float(np.mean(r_fit))
    med_fit  = float(np.median(np.abs(r_fit)))

    print(f"\n  after refit (NO_HB train):")
    print(f"    RMSE = {rmse_fit:.4f}  (was {rmse_def:.4f},  Δ={rmse_def-rmse_fit:+.4f})")
    print(f"    MAE  = {mae_fit:.4f}  (was {mae_def:.4f})")
    print(f"    BIAS = {bias_fit:+.4f}  (was {bias_def:+.4f})")
    print(f"    Median|Δ| = {med_fit:.4f}")

    # c_ES(T) check
    print(f"\n  c_ES(T) = A_ES + B_ES/T²:")
    Ts = np.array([273., 298., 313., 333., 353., 373.])
    cd = DEFAULT_AES + DEFAULT_BES / Ts**2
    cf = A_fit + B_fit / Ts**2
    print(f"  {'T':>6}  {'c_ES default':>13}  {'c_ES fit':>13}  {'ratio':>8}")
    for T, dval, fval in zip(Ts, cd, cf):
        print(f"  {T:>6.1f}  {dval:>13.2f}  {fval:>13.2f}  {fval/dval:>8.4f}")

    # Save predictions + params
    train_out = train.copy()
    train_out['ln_gamma_pred_s1'] = compute_pred_lngamma(A_fit, B_fit)
    train_out['residual_s1'] = train_out['ln_gamma_pred_s1'] - ln_g_exp
    train_out.to_parquet(ROOT / 'refit_data/refit_results/stage1_predictions.parquet', index=False)

    params_out = {
        'stage': 'stage1_no_hb_AES_BES',
        'method': 'scipy.optimize.least_squares(loss=soft_l1, f_scale=0.5, trf, max_nfev=50)',
        'data': {
            'subset': 'subset_no_hb (train)',
            'n_records': int(n),
            'n_pairs': int(train['pair_key'].nunique()),
            'T_range_K': [float(T_arr.min()), float(T_arr.max())],
        },
        'fitted': {'A_ES': A_fit, 'B_ES': B_fit},
        'defaults':  {'A_ES': DEFAULT_AES, 'B_ES': DEFAULT_BES,
                      'c_OH_OH': DEFAULT_C_OH_OH, 'c_OH_OT': DEFAULT_C_OH_OT, 'c_OT_OT': DEFAULT_C_OT_OT},
        'metrics': {
            'baseline': {'RMSE': rmse_def, 'MAE': mae_def, 'BIAS': bias_def},
            'refit':    {'RMSE': rmse_fit, 'MAE': mae_fit, 'BIAS': bias_fit, 'median_abs': med_fit},
        },
        'optimization': {
            'status': int(result.status), 'message': str(result.message),
            'nfev': int(result.nfev), 'cost_final': float(result.cost),
            'time_min': elapsed/60.0,
        },
    }
    out_json = ROOT / 'refit_data/refit_results/stage1_params.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, 'w') as f: json.dump(params_out, f, indent=2)
    print(f"\nSaved:")
    print(f"  refit_data/refit_results/stage1_params.json")
    print(f"  refit_data/refit_results/stage1_predictions.parquet")

    print("\n" + "=" * 70)
    print(f"✅ Stage 1 DONE   A_ES: {DEFAULT_AES:.0f}→{A_fit:.0f}  "
          f"B_ES: {DEFAULT_BES:.2e}→{B_fit:.2e}   "
          f"RMSE: {rmse_def:.4f}→{rmse_fit:.4f}")
    print("=" * 70)
