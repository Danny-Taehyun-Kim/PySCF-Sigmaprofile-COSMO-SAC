"""Phase C-3c: Test set evaluation with sequential refit params.

Evaluates Hsieh defaults vs sequential-refit (5 params) on the held-out
test set (10,175 records, 1,679 pairs). Compares with train-set RMSE
per subset to assess generalization / overfit.
"""
import sys, time, json
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/build')
import cCOSMO
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SIGMA_DIR = ROOT / 'sigma_profiles' / 'main'


if __name__ == "__main__":
    with open(ROOT / 'refit_data/refit_results/sequential_final_params.json') as f:
        final = json.load(f)
    PARAMS_REFIT   = final['final_params']
    PARAMS_DEFAULT = final['hsieh_defaults']

    X_DIL = 1e-6

    print("=" * 70)
    print("Phase C-3c: Test Set Evaluation")
    print("=" * 70)
    print("\nSequential refit params:")
    for k in ['A_ES', 'B_ES', 'c_OH_OH', 'c_OH_OT', 'c_OT_OT']:
        print(f"  {k:>10}: {PARAMS_REFIT[k]:>14.4e}   (default {PARAMS_DEFAULT[k]:>14.4e})")

    # ----- 1. Load test set -----
    print("\n[1/5] Loading test set ...")
    test = pd.read_parquet(ROOT / 'refit_data/training/test_set.parquet')
    test['pair_key'] = test.apply(
        lambda r: (int(min(r['cid1'], r['cid2'])), int(max(r['cid1'], r['cid2']))), axis=1)
    print(f"  records: {len(test):,}")
    print(f"  pairs:   {test['pair_key'].nunique():,}")
    print(f"  by system_class:")
    for cls, n in test['system_class'].value_counts().items():
        print(f"    {cls}: {n:,}")

    T_arr     = test['T_K'].values.astype(float)
    ln_g_exp  = test['ln_gamma_exp'].values.astype(float)
    cid1_arr  = test['cid1'].values.astype(int)
    cid2_arr  = test['cid2'].values.astype(int)
    which_arr = test['which'].astype(str).values
    n         = len(test)
    solute_first_arr = np.array([w.startswith('gamma1') or w == 'gamma_inf' for w in which_arr])

    # ----- 2. Load σ-profiles -----
    print("\n[2/5] Loading σ-profiles ...")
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
    print("\n[3/5] Pre-caching COSMO3 instances ...")
    unique_pairs = test[['cid1','cid2']].drop_duplicates().values
    cache = {}
    t0 = time.time()
    for c1, c2 in unique_pairs:
        key = (int(c1), int(c2))
        if key not in cache:
            try: cache[key] = cCOSMO.COSMO3([str(c1), str(c2)], db)
            except Exception as e: print(f"  cosmo3 fail ({c1},{c2}): {e}")
    print(f"  cached {len(cache):,} pair instances in {time.time()-t0:.1f}s")
    cosmo_per_record = [cache.get((int(cid1_arr[i]), int(cid2_arr[i]))) for i in range(n)]
    miss = sum(1 for c in cosmo_per_record if c is None)
    if miss: print(f"  WARN: {miss} records lack COSMO instance")

    # ----- 4. Compute predictions with both param sets -----
    print("\n[4/5] Computing predictions ...")

    def set_params_all(p):
        for cosmo in cache.values():
            c = cosmo.get_mutable_COSMO_constants()
            c.A_ES = p['A_ES']; c.B_ES = p['B_ES']
            c.c_OH_OH = p['c_OH_OH']; c.c_OH_OT = p['c_OH_OT']; c.c_OT_OT = p['c_OT_OT']

    def predict(params):
        set_params_all(params)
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

    t0 = time.time()
    ln_g_default = predict(PARAMS_DEFAULT)
    print(f"  default predicted in {time.time()-t0:.1f}s")
    t0 = time.time()
    ln_g_refit = predict(PARAMS_REFIT)
    print(f"  refit   predicted in {time.time()-t0:.1f}s")

    mask = ~(np.isnan(ln_g_default) | np.isnan(ln_g_refit))
    n_valid = int(mask.sum())
    print(f"  valid predictions: {n_valid:,}/{n:,}")
    r_def = ln_g_default[mask] - ln_g_exp[mask]
    r_fit = ln_g_refit[mask]   - ln_g_exp[mask]

    def stats(r):
        return {
            'rmse': float(np.sqrt(np.mean(r**2))),
            'mae':  float(np.mean(np.abs(r))),
            'bias': float(np.mean(r)),
            'median_abs': float(np.median(np.abs(r))),
        }

    # ----- 5. Reports -----
    print("\n" + "=" * 70)
    print("OVERALL TEST RESULTS")
    print("=" * 70)
    s_d = stats(r_def); s_r = stats(r_fit)
    print(f"\n  Default (Hsieh) on test:")
    print(f"    RMSE: {s_d['rmse']:.4f}   MAE: {s_d['mae']:.4f}   BIAS: {s_d['bias']:+.4f}   Median|Δ|: {s_d['median_abs']:.4f}")
    print(f"\n  Refit (sequential) on test:")
    print(f"    RMSE: {s_r['rmse']:.4f}   MAE: {s_r['mae']:.4f}   BIAS: {s_r['bias']:+.4f}   Median|Δ|: {s_r['median_abs']:.4f}")
    print(f"\n  Improvement (refit vs default):")
    print(f"    RMSE: {(1 - s_r['rmse']/s_d['rmse'])*100:+.1f}%")
    print(f"    MAE:  {(1 - s_r['mae']/s_d['mae'])*100:+.1f}%")
    print(f"    Median|Δ|: {(1 - s_r['median_abs']/s_d['median_abs'])*100:+.1f}%")

    # Per-subset
    test_v = test[mask].copy()
    test_v['residual_default'] = r_def
    test_v['residual_refit']   = r_fit

    print("\n" + "=" * 70)
    print("PER-SUBSET BREAKDOWN (test)")
    print("=" * 70)
    print(f"\n{'Subset':<8} {'n':>6}  {'Def RMSE':>10}  {'Fit RMSE':>10}  {'Improv':>7}  "
          f"{'Def BIAS':>10}  {'Fit BIAS':>10}  {'Fit Med|Δ|':>10}")
    print('-' * 90)
    subset_results = {}
    for cls in ['NO_HB', 'HB_OH', 'HB_OT']:
        sub = test_v[test_v.system_class == cls]
        if not len(sub): continue
        sd = stats(sub['residual_default'].values)
        sf = stats(sub['residual_refit'].values)
        imp = (1 - sf['rmse']/sd['rmse'])*100
        print(f"{cls:<8} {len(sub):>6,}  {sd['rmse']:>10.4f}  {sf['rmse']:>10.4f}  {imp:>+6.1f}%  "
              f"{sd['bias']:>+10.4f}  {sf['bias']:>+10.4f}  {sf['median_abs']:>10.4f}")
        subset_results[cls] = {'n': int(len(sub)), 'default': sd, 'refit': sf, 'improvement_pct': imp}

    # Train vs Test comparison
    print("\n" + "=" * 70)
    print("TRAIN vs TEST COMPARISON (refit only)")
    print("=" * 70)

    # Per-subset train RMSE comes from the stage prediction files
    # Stage 1 = NO_HB w/ refit params, Stage 2 = HB_OH w/ S1+S2 params,
    # Stage 3 = HB_OT w/ S1+S2+S3 params.
    # Note Stage 1/2 train metrics are WITHOUT later-stage corrections.
    # For an apples-to-apples train vs test (both with full 5 params),
    # we recompute train predictions with full params here too is overkill;
    # use the stage's own refit metric which IS the right comparison
    # (each stage refit = applied during that stage).
    print(f"\n{'Subset':<8}  {'Train RMSE':>12}  {'Test RMSE':>11}  {'Δ':>8}  {'Generalization':>17}")
    print('-' * 70)
    TRAIN_RMSE = {
        'NO_HB': final['per_stage_RMSE']['stage1_no_hb_refit'],
        'HB_OH': final['per_stage_RMSE']['stage2_hb_oh_refit'],
        'HB_OT': final['per_stage_RMSE']['stage3_hb_ot_refit'],
    }
    for cls in ['NO_HB', 'HB_OH', 'HB_OT']:
        if cls not in subset_results: continue
        tr = TRAIN_RMSE[cls]
        te = subset_results[cls]['refit']['rmse']
        diff = te - tr
        ratio = abs(diff)/tr if tr else 0
        if ratio < 0.05:   gen = '✅ Excellent'
        elif ratio < 0.10: gen = '✓ Good'
        elif ratio < 0.20: gen = '⚠ Moderate'
        else:              gen = '❌ Poor'
        print(f"{cls:<8}  {tr:>12.4f}  {te:>11.4f}  {diff:>+8.4f}  {gen:>17}")

    # γ_exp magnitude buckets
    print("\n" + "=" * 70)
    print("TEST RMSE BY γ_exp MAGNITUDE")
    print("=" * 70)
    print(f"\n  {'Range':<25} {'n':>6}  {'Def RMSE':>10}  {'Fit RMSE':>10}  {'Improv':>7}")
    gamma_buckets_results = {}
    for lbl, lo, hi in [('γ<1 (negative dev)', 1e-3, 1.0),
                        ('1≤γ<2 (mild)', 1.0, 2.0),
                        ('2≤γ<5', 2.0, 5.0),
                        ('5≤γ<20', 5.0, 20.0),
                        ('20≤γ<100', 20.0, 100.0),
                        ('100≤γ≤10000', 100.0, 1e4)]:
        sub = test_v[(test_v.gamma_inf_exp >= lo) & (test_v.gamma_inf_exp < hi)]
        if not len(sub): continue
        rmse_d = float(np.sqrt(np.mean(sub['residual_default']**2)))
        rmse_r = float(np.sqrt(np.mean(sub['residual_refit']**2)))
        imp = (1 - rmse_r/rmse_d)*100 if rmse_d else 0
        print(f"  {lbl:<25} {len(sub):>6,}  {rmse_d:>10.4f}  {rmse_r:>10.4f}  {imp:>+6.1f}%")
        gamma_buckets_results[lbl] = {'n': int(len(sub)),
                                       'rmse_default': rmse_d, 'rmse_refit': rmse_r, 'imp_pct': imp}

    # Residual percentiles
    print("\n  Refit residual percentiles:")
    for p in [5, 25, 50, 75, 95]:
        print(f"    {p:>3}%: {np.percentile(r_fit, p):+.3f}")
    print("\n  Refit |residual| percentiles:")
    for p in [50, 75, 90, 95, 99]:
        print(f"    {p:>3}%: {np.percentile(np.abs(r_fit), p):.3f}")

    # Save
    out_dir = ROOT / 'refit_data/test_evaluation'
    out_dir.mkdir(parents=True, exist_ok=True)
    test_v.to_parquet(out_dir / 'test_predictions.parquet', index=False)
    results_summary = {
        'method': 'Sequential refit (5 params) — Hsieh COSMO3',
        'test_set': {
            'n_records': int(n), 'n_valid': int(n_valid),
            'n_pairs': int(test['pair_key'].nunique()),
        },
        'sequential_params': PARAMS_REFIT,
        'overall': {
            'default': s_d, 'refit': s_r,
            'rmse_improvement_pct': (1 - s_r['rmse']/s_d['rmse'])*100,
            'mae_improvement_pct':  (1 - s_r['mae']/s_d['mae'])*100,
            'median_improvement_pct': (1 - s_r['median_abs']/s_d['median_abs'])*100,
        },
        'per_subset': subset_results,
        'train_vs_test_refit_rmse': {
            cls: {'train': TRAIN_RMSE[cls], 'test': subset_results[cls]['refit']['rmse']}
            for cls in subset_results
        },
        'by_gamma_bucket': gamma_buckets_results,
        'residual_refit_percentiles': {
            f'p{p}': float(np.percentile(r_fit, p)) for p in [5,25,50,75,95]
        },
        'abs_residual_refit_percentiles': {
            f'p{p}': float(np.percentile(np.abs(r_fit), p)) for p in [50,75,90,95,99]
        },
    }
    with open(out_dir / 'test_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)

    print("\n" + "=" * 70)
    print(f"✅ Phase C-3c COMPLETE  test RMSE: {s_d['rmse']:.4f} (default) → {s_r['rmse']:.4f} (refit, {(1-s_r['rmse']/s_d['rmse'])*100:+.1f}%)")
    print("=" * 70)
    print(f"\nSaved:")
    print(f"  refit_data/test_evaluation/test_predictions.parquet  ({n_valid:,} rows)")
    print(f"  refit_data/test_evaluation/test_results.json")
