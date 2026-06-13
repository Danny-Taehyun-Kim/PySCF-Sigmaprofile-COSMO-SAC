"""Phase C-3b Stage 2: Refit c_OH_OH, c_OH_OT on HB_OH training subset.

Stage 1 (A_ES, B_ES) parameters locked. c_OT_OT held at default.
NLLS soft_l1 on 18,118 records.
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

# Load Stage 1 params


if __name__ == "__main__":
    with open(ROOT / 'refit_data/refit_results/stage1_params.json') as f:
        stage1 = json.load(f)
    A_ES_FIT = float(stage1['fitted']['A_ES'])
    B_ES_FIT = float(stage1['fitted']['B_ES'])

    # Hsieh defaults
    DEFAULT_C_OH_OH = 4013.78
    DEFAULT_C_OH_OT = 3016.43
    DEFAULT_C_OT_OT = 932.31    # fixed in stage 2

    X_DIL = 1e-6

    print("=" * 70)
    print("Phase C-3b Stage 2: Refit c_OH_OH, c_OH_OT on HB_OH subset")
    print("=" * 70)
    print(f"\nStage 1 (locked):   A_ES = {A_ES_FIT:.2f},  B_ES = {B_ES_FIT:.4e}")
    print(f"To fit:              c_OH_OH (start {DEFAULT_C_OH_OH}),  c_OH_OT (start {DEFAULT_C_OH_OT})")
    print(f"Fixed at default:    c_OT_OT = {DEFAULT_C_OT_OT}")

    # ----- 1. Load HB_OH training -----
    print("\n[1/6] Loading HB_OH training subset ...")
    train = pd.read_parquet(ROOT / 'refit_data/training/subset_hb_oh.parquet')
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

    # ----- 3. Cache COSMO3 instances per pair -----
    print("\n[3/6] Pre-caching COSMO3 instances ...")
    unique_pairs = train[['cid1','cid2']].drop_duplicates().values
    cache = {}
    t0 = time.time()
    for c1, c2 in unique_pairs:
        key = (int(c1), int(c2))
        if key not in cache:
            try:
                cache[key] = cCOSMO.COSMO3([str(c1), str(c2)], db)
            except Exception as e:
                print(f"  cosmo3 fail ({c1},{c2}): {e}")
    print(f"  cached {len(cache):,} pair instances in {time.time()-t0:.1f}s")
    cosmo_per_record = [cache.get((int(cid1_arr[i]), int(cid2_arr[i]))) for i in range(n)]
    miss = sum(1 for c in cosmo_per_record if c is None)
    if miss: print(f"  WARN: {miss:,} records have no COSMO instance (will produce NaN)")

    # ----- 4. Residual function -----
    print("\n[4/6] Residual function setup ...")

    def set_params_all(c_OH_OH, c_OH_OT):
        """Update c_OH_OH / c_OH_OT on every cached COSMO instance;
           Stage 1 ES locked, c_OT_OT at default."""
        for cosmo in cache.values():
            c = cosmo.get_mutable_COSMO_constants()
            c.A_ES    = A_ES_FIT
            c.B_ES    = B_ES_FIT
            c.c_OH_OH = c_OH_OH
            c.c_OH_OT = c_OH_OT
            c.c_OT_OT = DEFAULT_C_OT_OT


    def compute_pred(c_OH_OH, c_OH_OT):
        set_params_all(c_OH_OH, c_OH_OT)
        pred = np.empty(n)
        for i in range(n):
            cosmo = cosmo_per_record[i]
            if cosmo is None:
                pred[i] = np.nan; continue
            T = T_arr[i]
            try:
                if solute_first_arr[i]:
                    x = np.array([X_DIL, 1.0 - X_DIL])
                    pred[i] = cosmo.get_lngamma(T, x)[0]
                else:
                    x = np.array([1.0 - X_DIL, X_DIL])
                    pred[i] = cosmo.get_lngamma(T, x)[1]
            except Exception:
                pred[i] = np.nan
        return pred


    def residual(params):
        cOH_OH, cOH_OT = params
        pred = compute_pred(cOH_OH, cOH_OT)
        r = pred - ln_g_exp
        r = np.where(np.isfinite(r), r, 100.0)
        return r


    # Sanity at (Stage 1 ES + default c_HB)
    print(f"\n  sanity @ (Stage 1 ES) + (Hsieh c_HB defaults) ...")
    t0 = time.time()
    r0 = residual([DEFAULT_C_OH_OH, DEFAULT_C_OH_OT])
    t_eval = time.time() - t0
    rmse_def = float(np.sqrt(np.mean(r0**2)))
    mae_def  = float(np.mean(np.abs(r0)))
    bias_def = float(np.mean(r0))
    print(f"    eval time: {t_eval:.1f}s for {n:,} records ({n/t_eval:.0f}/s)")
    print(f"    RMSE = {rmse_def:.4f}")
    print(f"    MAE  = {mae_def:.4f}")
    print(f"    BIAS = {bias_def:+.4f}")
    print(f"    (HB_OH original baseline was 0.934 with all-Hsieh defaults)")

    # ----- 5. NLLS -----
    print("\n[5/6] NLLS (soft_l1, f_scale=0.5) ...")
    t0 = time.time()
    result = least_squares(
        residual,
        x0=[DEFAULT_C_OH_OH, DEFAULT_C_OH_OT],
        bounds=([100.0, 100.0], [20000.0, 20000.0]),
        loss='soft_l1', f_scale=0.5, method='trf',
        verbose=2, max_nfev=50, diff_step=1e-3,
    )
    elapsed = time.time() - t0
    cOH_OH_fit, cOH_OT_fit = float(result.x[0]), float(result.x[1])
    print(f"\n  done in {elapsed/60:.1f} min  nfev={result.nfev}  status={result.status}")
    print(f"  msg: {result.message}")
    print(f"\n  fitted:")
    print(f"    c_OH_OH = {cOH_OH_fit:.2f}  (default {DEFAULT_C_OH_OH:.2f},  ratio {cOH_OH_fit/DEFAULT_C_OH_OH:.3f})")
    print(f"    c_OH_OT = {cOH_OT_fit:.2f}  (default {DEFAULT_C_OH_OT:.2f},  ratio {cOH_OT_fit/DEFAULT_C_OH_OT:.3f})")

    # ----- 6. Final eval + save -----
    print("\n[6/6] Final eval + save ...")
    r_fit = residual([cOH_OH_fit, cOH_OT_fit])
    rmse_fit = float(np.sqrt(np.mean(r_fit**2)))
    mae_fit  = float(np.mean(np.abs(r_fit)))
    bias_fit = float(np.mean(r_fit))
    med_fit  = float(np.median(np.abs(r_fit)))

    print(f"\n  after Stage 2:")
    print(f"    RMSE = {rmse_fit:.4f}   (S1-only: {rmse_def:.4f},  baseline: 0.934)")
    print(f"    MAE  = {mae_fit:.4f}")
    print(f"    BIAS = {bias_fit:+.4f}   (S1-only: {bias_def:+.4f})")
    print(f"    Median|Δ| = {med_fit:.4f}")
    imp_from_S1 = (rmse_def - rmse_fit) / rmse_def * 100
    imp_from_baseline = (0.934 - rmse_fit) / 0.934 * 100
    print(f"    improvement vs S1-only:  {imp_from_S1:+.1f}%")
    print(f"    improvement vs baseline: {imp_from_baseline:+.1f}%")

    train_out = train.copy()
    train_out['ln_gamma_pred_s2'] = compute_pred(cOH_OH_fit, cOH_OT_fit)
    train_out['residual_s2'] = train_out['ln_gamma_pred_s2'] - ln_g_exp
    train_out.to_parquet(ROOT / 'refit_data/refit_results/stage2_predictions.parquet', index=False)

    params_out = {
        'stage': 'stage2_hb_oh_cOH_OH_cOH_OT',
        'method': 'scipy.optimize.least_squares(loss=soft_l1, f_scale=0.5, trf, max_nfev=50)',
        'data': {
            'subset': 'subset_hb_oh (train)',
            'n_records': int(n),
            'n_pairs': int(train['pair_key'].nunique()),
            'T_range_K': [float(T_arr.min()), float(T_arr.max())],
        },
        'locked_from_stage1': {'A_ES': A_ES_FIT, 'B_ES': B_ES_FIT},
        'fitted':   {'c_OH_OH': cOH_OH_fit, 'c_OH_OT': cOH_OT_fit},
        'fixed':    {'c_OT_OT': DEFAULT_C_OT_OT},
        'defaults': {'c_OH_OH': DEFAULT_C_OH_OH, 'c_OH_OT': DEFAULT_C_OH_OT, 'c_OT_OT': DEFAULT_C_OT_OT},
        'metrics': {
            'baseline_HB_OH_all_defaults': 0.934,
            'pre_stage2': {'RMSE': rmse_def, 'MAE': mae_def, 'BIAS': bias_def},
            'refit':      {'RMSE': rmse_fit, 'MAE': mae_fit, 'BIAS': bias_fit, 'median_abs': med_fit},
            'improvement_pct_vs_S1':       imp_from_S1,
            'improvement_pct_vs_baseline': imp_from_baseline,
        },
        'optimization': {
            'status': int(result.status), 'message': str(result.message),
            'nfev': int(result.nfev), 'cost_final': float(result.cost),
            'time_min': elapsed/60.0,
        },
    }
    out_json = ROOT / 'refit_data/refit_results/stage2_params.json'
    with open(out_json, 'w') as f: json.dump(params_out, f, indent=2)
    print(f"\nSaved:")
    print(f"  {out_json.relative_to(ROOT)}")
    print(f"  refit_data/refit_results/stage2_predictions.parquet")

    print("\n" + "=" * 70)
    print(f"✅ Stage 2 DONE   c_OH_OH: {DEFAULT_C_OH_OH:.0f}→{cOH_OH_fit:.0f}   "
          f"c_OH_OT: {DEFAULT_C_OH_OT:.0f}→{cOH_OT_fit:.0f}   "
          f"RMSE: {rmse_def:.4f}→{rmse_fit:.4f}")
    print("=" * 70)
