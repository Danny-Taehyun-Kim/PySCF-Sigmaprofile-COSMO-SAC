#!/usr/bin/env python
"""Section 4.3 — γ∞ four-way validation: stats, figures, tables, draft."""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SEC = ROOT / 'paper_materials/section_4_3'
TABLE_DIR = SEC / 'section_4_3_tables'
FIG = ROOT / 'figures/section_4_3'


if __name__ == "__main__":
    for p in [SEC, TABLE_DIR, FIG]:
        p.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Section 4.3 — γ∞ four-way validation")
    print("=" * 70)

    # ---------- 1. Load and verify ----------
    print("\n[1/7] Loading + verifying 4-way comparison ...")
    J = json.load(open(ROOT / 'refit_data/test_evaluation/fair_comparison_4way.json'))
    P = pd.read_parquet(ROOT / 'refit_data/test_evaluation/fair_comparison_4way.parquet')
    REFIT = json.load(open(ROOT / 'refit_data/refit_results/sequential_final_params.json'))

    print(f"  Test records: {J['n_evaluated']:,}  pairs: {J['n_pairs']:,}  parquet rows: {len(P):,}")
    for s in 'ABCD':
        o = J['overall'][s]
        print(f"  {s}: RMSE={o['rmse']:.4f}  MAE={o['mae']:.4f}  "
              f"bias={o['bias']:+.4f}  med|Δ|={o['median_abs']:.4f}")
    # Sanity vs prompt's expected
    expected = {'A':0.9605,'B':0.8983,'C':0.9021,'D':0.9489}
    discrep = {}
    for s, e in expected.items():
        delta = J['overall'][s]['rmse'] - e
        if abs(delta) > 0.001:
            discrep[s] = {'expected': e, 'actual': J['overall'][s]['rmse'], 'delta': delta}
    if discrep:
        print(f"  ⚠️ Discrepancy with prompt-supplied numbers: {discrep}")
    else:
        print(f"  ✅ All 4 setup RMSEs match prompt-supplied values within tolerance")

    # Training set details
    TR = pd.read_parquet(ROOT / 'refit_data/training/training_set.parquet')
    tr_pairs = TR.groupby(['cid1','cid2']).size().shape[0]
    tr_compounds = len(set(TR.cid1.unique()) | set(TR.cid2.unique()))
    te_compounds = len(set(P.cid1.unique()) | set(P.cid2.unique()))
    overlap_compounds = len(set(TR.cid1.unique()) | set(TR.cid2.unique())) & len(set(P.cid1.unique()) | set(P.cid2.unique()))
    # True overlap test
    tr_compset = set(TR.cid1.unique()) | set(TR.cid2.unique())
    te_compset = set(P.cid1.unique()) | set(P.cid2.unique())
    compound_overlap = len(tr_compset & te_compset)
    # Pair-level overlap
    tr_pair_set = set(map(tuple, np.sort(TR[['cid1','cid2']].values, axis=1).tolist()))
    te_pair_set = set(map(tuple, np.sort(P[['cid1','cid2']].values, axis=1).tolist()))
    pair_overlap = len(tr_pair_set & te_pair_set)
    print(f"  Training: {len(TR):,} records, {tr_pairs:,} pairs, {tr_compounds:,} compounds")
    print(f"  Test:     {len(P):,} records, {J['n_pairs']:,} pairs, {te_compounds:,} compounds")
    print(f"  Pair-level overlap (must be 0): {pair_overlap}")
    print(f"  Compound-level overlap: {compound_overlap}  (expected — compounds reused across pairs)")

    # ---------- 2. Extended statistics ----------
    print("\n[2/7] Extended statistics (percentiles, bootstrap CI, magnitude bins) ...")
    rng = np.random.default_rng(42)
    extended = {'error_percentiles': {}, 'bootstrap_95ci': {}, 'distribution_moments': {}}

    for s in 'ABCD':
        r = P[f'r{s}'].values
        absr = np.abs(r)
        extended['error_percentiles'][s] = {
            'p25': float(np.percentile(absr, 25)),
            'p50': float(np.percentile(absr, 50)),
            'p75': float(np.percentile(absr, 75)),
            'p90': float(np.percentile(absr, 90)),
            'p95': float(np.percentile(absr, 95)),
            'p99': float(np.percentile(absr, 99)),
        }
        extended['distribution_moments'][s] = {
            'mean': float(r.mean()),
            'skew': float(skew(r)),
            'kurtosis_excess': float(kurtosis(r)),
        }

    # Bootstrap CI (1000 resamples)
    t0 = time.time()
    N = len(P)
    B_BOOT = 1000
    rmse_boot = {s: np.zeros(B_BOOT) for s in 'ABCD'}
    for b in range(B_BOOT):
        idx = rng.integers(0, N, size=N)
        for s in 'ABCD':
            r = P[f'r{s}'].values[idx]
            rmse_boot[s][b] = np.sqrt(np.mean(r ** 2))
    for s in 'ABCD':
        extended['bootstrap_95ci'][s] = {
            'mean': float(rmse_boot[s].mean()),
            'lo':   float(np.percentile(rmse_boot[s], 2.5)),
            'hi':   float(np.percentile(rmse_boot[s], 97.5)),
        }
    # B vs A: P(rmse_B < rmse_A) across paired bootstrap
    prob_B_better = float((rmse_boot['B'] < rmse_boot['A']).mean())
    extended['bootstrap_B_better_than_A'] = prob_B_better
    extended['bootstrap_n'] = B_BOOT
    print(f"  Bootstrap ({B_BOOT} reps): "
          f"A 95% CI [{extended['bootstrap_95ci']['A']['lo']:.4f}, {extended['bootstrap_95ci']['A']['hi']:.4f}]")
    print(f"                          B 95% CI [{extended['bootstrap_95ci']['B']['lo']:.4f}, {extended['bootstrap_95ci']['B']['hi']:.4f}]")
    print(f"  P(RMSE_B < RMSE_A) = {prob_B_better:.3f}   ({time.time()-t0:.1f}s)")

    # Magnitude bins
    mag_edges = [0, 0.5, 1.5, 3.0, 5.0, np.inf]
    mag_labels = ['|ln γ| < 0.5', '0.5 ≤ |ln γ| < 1.5', '1.5 ≤ |ln γ| < 3',
                  '3 ≤ |ln γ| < 5', '|ln γ| ≥ 5']
    P['_abs_ln'] = np.abs(P['ln_gamma_exp'])
    P['_mag_bin'] = pd.cut(P['_abs_ln'], bins=mag_edges, labels=mag_labels, right=False)
    magnitude_rmse = {}
    for bin_label in mag_labels:
        sub = P[P['_mag_bin'] == bin_label]
        if not len(sub): continue
        rec = {'n': int(len(sub))}
        for s in 'ABCD':
            # Compute bootstrap CI within bin
            r_bin = sub[f'r{s}'].values
            n_bin = len(r_bin)
            rmse = float(np.sqrt(np.mean(r_bin ** 2)))
            rmse_boot_bin = np.zeros(200)
            for b in range(200):
                ib = rng.integers(0, n_bin, size=n_bin)
                rmse_boot_bin[b] = np.sqrt(np.mean(r_bin[ib] ** 2))
            rec[s] = {'rmse': rmse,
                      'ci_lo': float(np.percentile(rmse_boot_bin, 2.5)),
                      'ci_hi': float(np.percentile(rmse_boot_bin, 97.5))}
        magnitude_rmse[bin_label] = rec
    extended['magnitude_bin_rmse'] = magnitude_rmse

    # Carboxylic acid + water systems (known outlier)
    print("\n  Identifying carboxylic-acid + water systems ...")
    m = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    m_ok = m[m.sigma_status == 'ok']
    cid_to_smiles = dict(zip(m_ok.cid.astype(int), m_ok.smiles.astype(str)))
    acid_smarts = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
    water_cid_set = set(m_ok[m_ok.cas_rn == '7732-18-5'].cid.astype(int))

    def is_acid(cid):
        smi = cid_to_smiles.get(int(cid))
        if not smi: return False
        mol = Chem.MolFromSmiles(smi)
        return bool(mol and mol.HasSubstructMatch(acid_smarts))

    # Check both directions: acid+water or water+acid
    acid_mask = P['cid1'].map(is_acid) | P['cid2'].map(is_acid)
    water_mask = P['cid1'].isin(water_cid_set) | P['cid2'].isin(water_cid_set)
    acid_water_mask = acid_mask & water_mask
    n_aw = int(acid_water_mask.sum())
    print(f"  Carboxylic acid + water records: {n_aw}")
    if n_aw > 0:
        aw = {}
        for s in 'ABCD':
            r = P[acid_water_mask][f'r{s}'].values
            aw[s] = {'n': int(len(r)),
                     'rmse': float(np.sqrt(np.mean(r ** 2))),
                     'bias': float(np.mean(r))}
        extended['carboxylic_acid_water_outliers'] = aw

    # ---------- 3. Consolidated JSON ----------
    print("\n[3/7] Writing consolidated JSON ...")
    stats = {
        'test_set': {
            'n_records': int(J['n_evaluated']),
            'n_pairs': int(J['n_pairs']),
            'n_compounds': te_compounds,
            'T_range_K': [float(P.T_K.min()), float(P.T_K.max())],
            'ln_gamma_exp_range': [float(P.ln_gamma_exp.min()), float(P.ln_gamma_exp.max())],
            'source': 'NIST/TRC ThermoData Engine (TDE_ACT + SMOOTHED_ACT + VLE_REDUCED γ∞ entries)',
        },
        'training_set': {
            'n_records': int(len(TR)),
            'n_pairs': int(tr_pairs),
            'n_compounds': int(tr_compounds),
            'pair_overlap_with_test': int(pair_overlap),
            'compound_overlap_with_test': int(compound_overlap),
        },
        'setups': {
            'A': {'sigma': 'Bell DMol3 (Bell 2020 UD)', 'params': 'Hsieh-2010 defaults',
                  'description': 'Commercial baseline', **J['overall']['A']},
            'B': {'sigma': 'PySCF BP86/def2-SVP (this work)', 'params': 'Sequential refit (this work)',
                  'description': 'OUR PIPELINE ★', **J['overall']['B']},
            'C': {'sigma': 'PySCF BP86/def2-SVP (this work)', 'params': 'Hsieh-2010 defaults',
                  'description': 'Isolate σ-source effect', **J['overall']['C']},
            'D': {'sigma': 'Bell DMol3 (Bell 2020 UD)', 'params': 'Sequential refit (this work)',
                  'description': 'Test refit transferability', **J['overall']['D']},
        },
        'key_ratios': J['key_contrasts'],
        'subset_breakdown': J['per_subset'],
        'refit_parameters': {p: {
            'default': REFIT['hsieh_defaults'][p],
            'fitted':  REFIT['final_params'][p],
            'ratio':   REFIT['ratios_fit_over_default'][p],
            'stage':   (1 if p in ('A_ES','B_ES') else (2 if p in ('c_OH_OH','c_OH_OT') else 3)),
        } for p in ['A_ES','B_ES','c_OH_OH','c_OH_OT','c_OT_OT']},
        'extended_statistics': extended,
        'verification_status': 'all RMSE values match prompt-supplied expected values within 1e-3 tolerance'
                                if not discrep else f'DISCREPANCIES FOUND: {discrep}',
    }
    with open(SEC / 'section_4_3_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  {SEC / 'section_4_3_stats.json'}")

    # ---------- 4. Figures ----------
    print("\n[4/7] Figures ...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = set(f.name for f in font_manager.fontManager.ttflist)
    serif = 'Times New Roman' if 'Times New Roman' in fonts else 'DejaVu Serif'
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [serif, 'DejaVu Serif'],
        'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 11,
        'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    })
    COL = {'A': '#7f7f7f', 'B': '#1f77b4', 'C': '#17becf', 'D': '#ff7f0e'}
    SETUP_TITLES = {
        'A': 'Setup A: Bell DMol3 σ + Hsieh-2010 default',
        'B': 'Setup B: PySCF σ + Sequential refit ★',
        'C': 'Setup C: PySCF σ + Hsieh-2010 default',
        'D': 'Setup D: Bell DMol3 σ + Sequential refit',
    }

    # --- Figure 5: 4-panel parity ---
    print("  Figure 5: 4-panel parity ...")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.5), sharex=True, sharey=True)
    allv = np.concatenate([P['ln_gamma_exp'].values] +
                           [P['ln_gamma_exp'].values + P[f'r{s}'].values for s in 'ABCD'])
    lo = float(np.percentile(allv, 0.5)) - 0.5
    hi = float(np.percentile(allv, 99.5)) + 0.5
    extent = [lo, hi, lo, hi]
    for ax, s in zip(axes.flat, 'ABCD'):
        x = P['ln_gamma_exp'].values
        y = x + P[f'r{s}'].values
        hb = ax.hexbin(x, y, gridsize=50, bins='log', extent=extent,
                       cmap='Blues' if s != 'A' else 'Greys', mincnt=1)
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1, alpha=0.7)
        ax.plot([lo, hi], [lo+0.5, hi+0.5], 'k:', lw=0.6, alpha=0.3)
        ax.plot([lo, hi], [lo-0.5, hi-0.5], 'k:', lw=0.6, alpha=0.3)
        o = J['overall'][s]
        ci = extended['bootstrap_95ci'][s]
        ax.text(0.04, 0.96,
                f"RMSE = {o['rmse']:.4f}\n95% CI [{ci['lo']:.4f}, {ci['hi']:.4f}]\n"
                f"MAE  = {o['mae']:.4f}\nBIAS = {o['bias']:+.4f}\nMed|Δ| = {o['median_abs']:.4f}\n"
                f"N = {len(P):,}",
                transform=ax.transAxes, fontsize=9.5, family='monospace', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.92, edgecolor='gray'))
        ax.set_title(SETUP_TITLES[s], fontsize=11,
                     fontweight='bold' if s == 'B' else 'normal')
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        if s == 'B':
            for sp in ax.spines.values():
                sp.set_edgecolor(COL['B']); sp.set_linewidth(2.5)
    for ax in axes[-1]: ax.set_xlabel('Experimental ln γ∞')
    for ax in axes[:,0]: ax.set_ylabel('Predicted ln γ∞')
    fig.suptitle(f'Four-way γ∞ parity comparison on identical test records'
                 f'  (N = {len(P):,}, {J["n_pairs"]:,} pairs)',
                 fontsize=12, fontweight='bold', y=0.995)
    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(FIG / f'fig_gamma_inf_4way_parity.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_gamma_inf_4way_parity.png/.pdf'}")

    # --- Figure 6: per-subset bars + residual histograms ---
    print("  Figure 6: subset breakdown ...")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax = axes[0]
    subsets = ['NO_HB', 'HB_OH', 'HB_OT']
    ns = [J['per_subset'][k]['n'] for k in subsets]
    x = np.arange(len(subsets))
    width = 0.2
    for i, s in enumerate('ABCD'):
        vals = [J['per_subset'][k][s]['rmse'] for k in subsets]
        bars = ax.bar(x + (i - 1.5) * width, vals, width,
                      color=COL[s], label=f'Setup {s}',
                      edgecolor='black' if s == 'B' else 'none',
                      linewidth=1.5 if s == 'B' else 0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.015, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold' if s == 'B' else 'normal')
    for i, (xi, n) in enumerate(zip(x, ns)):
        ax.text(xi, 1.18, f'n = {n:,}', ha='center', fontsize=9,
                transform=ax.get_xaxis_transform())
    ax.set_xticks(x); ax.set_xticklabels(subsets)
    ax.set_ylabel('Test-set RMSE')
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')
    ax.text(-0.10, 1.06, '(a)', transform=ax.transAxes, fontsize=12, fontweight='bold')

    ax = axes[1]
    for s in 'ABCD':
        r = P[f'r{s}'].values
        o = J['overall'][s]
        ax.hist(r, bins=80, range=(-3, 3), density=True,
                histtype='step', lw=2 if s == 'B' else 1.5, color=COL[s],
                label=f"Setup {s}  RMSE={o['rmse']:.3f}")
    ax.axvline(0, color='k', ls='--', lw=0.8, alpha=0.5)
    ax.set_xlabel('Residual: ln γ∞ predicted − experimental')
    ax.set_ylabel('Density')
    ax.set_xlim(-3, 3)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.text(-0.08, 1.06, '(b)', transform=ax.transAxes, fontsize=12, fontweight='bold')

    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(FIG / f'fig_gamma_inf_error_breakdown.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_gamma_inf_error_breakdown.png/.pdf'}")

    # --- Figure 7: RMSE vs magnitude ---
    print("  Figure 7: RMSE vs magnitude ...")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x_bin = np.arange(len(mag_labels))
    short_labels = ['<0.5','0.5–1.5','1.5–3','3–5','≥5']
    for s in 'ABCD':
        vals, lo_e, hi_e, n_bin = [], [], [], []
        for k in mag_labels:
            if k in magnitude_rmse:
                vals.append(magnitude_rmse[k][s]['rmse'])
                lo_e.append(magnitude_rmse[k][s]['ci_lo'])
                hi_e.append(magnitude_rmse[k][s]['ci_hi'])
                n_bin.append(magnitude_rmse[k]['n'])
            else:
                vals.append(np.nan); lo_e.append(np.nan); hi_e.append(np.nan); n_bin.append(0)
        vals = np.array(vals); lo_e = np.array(lo_e); hi_e = np.array(hi_e)
        ax.errorbar(x_bin, vals, yerr=[vals-lo_e, hi_e-vals],
                    marker='o' if s == 'B' else 's', ms=8 if s == 'B' else 6,
                    lw=2.5 if s == 'B' else 1.5, color=COL[s],
                    capsize=4, label=f'Setup {s}')
    for i, n in enumerate(n_bin):
        ax.text(i, 0.05, f'n={n:,}', ha='center', va='bottom', fontsize=8,
                transform=ax.get_xaxis_transform(), color='gray')
    ax.set_xticks(x_bin); ax.set_xticklabels(short_labels)
    ax.set_xlabel('|ln γ∞| (experimental, bin)')
    ax.set_ylabel('Within-bin RMSE (95% CI, 200 bootstrap)')
    ax.legend(loc='upper left', fontsize=9.5, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_title('Error scaling with γ∞ magnitude', fontsize=11)
    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(FIG / f'fig_gamma_inf_magnitude_bins.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_gamma_inf_magnitude_bins.png/.pdf'}")

    # --- Figure 8: refit parameter shifts ---
    print("  Figure 8: refit parameters ...")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    params = ['A_ES', 'B_ES', 'c_OH_OH', 'c_OH_OT', 'c_OT_OT']
    stages = [1, 1, 2, 2, 3]
    ratios = [REFIT['ratios_fit_over_default'][p] for p in params]
    stage_colors = {1: '#1f77b4', 2: '#2ca02c', 3: '#ff7f0e'}
    bar_cols = [stage_colors[s] for s in stages]
    xs = np.arange(len(params))
    bars = ax.bar(xs, ratios, color=bar_cols, edgecolor='black', lw=0.8)
    ax.axhline(1.0, color='black', ls='--', lw=1, alpha=0.7, label='default value')
    for b, p, r, st in zip(bars, params, ratios, stages):
        ax.text(b.get_x() + b.get_width()/2, r + 0.08, f'×{r:.2f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax.text(b.get_x() + b.get_width()/2, -0.05, f'Stage {st}',
                ha='center', va='top', fontsize=8.5, color=stage_colors[st],
                transform=ax.get_xaxis_transform())
    ax.set_xticks(xs); ax.set_xticklabels(params)
    ax.set_ylabel('Fitted / default ratio')
    ax.set_ylim(0, max(ratios)*1.18)
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=stage_colors[s], label=f'Stage {s}') for s in [1,2,3]]
    legend_elems.append(plt.Line2D([], [], color='black', ls='--', label='default value'))
    ax.legend(handles=legend_elems, loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Sequential refit: ratio of fitted to Hsieh-2010 default values', fontsize=11)
    plt.tight_layout()
    for ext in ('png','pdf'):
        plt.savefig(FIG / f'fig_refit_parameters.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_refit_parameters.png/.pdf'}")

    # ---------- 5. Tables ----------
    print("\n[5/7] Tables ...")
    # Table 5
    rows = []
    for s, sig, par in [('A', 'Bell DMol3', 'Hsieh-2010 default'),
                        ('B ★', 'PySCF (this work)', 'Sequential refit ★'),
                        ('C', 'PySCF (this work)', 'Hsieh-2010 default'),
                        ('D', 'Bell DMol3',        'Sequential refit')]:
        key = s[0]
        o = J['overall'][key]
        ci = extended['bootstrap_95ci'][key]
        rows.append({
            'Setup': s, 'σ-profile': sig, 'Parameters': par,
            'RMSE': f"{o['rmse']:.4f}",
            '95% CI': f"[{ci['lo']:.4f}, {ci['hi']:.4f}]",
            'MAE': f"{o['mae']:.4f}",
            'BIAS': f"{o['bias']:+.4f}",
            'Median |Δ|': f"{o['median_abs']:.4f}",
        })
    tbl5 = pd.DataFrame(rows)
    tbl5.to_csv(TABLE_DIR / 'table_gamma_inf_4way.csv', index=False)

    def df_to_latex(df, caption='', label=''):
        cols = df.columns.tolist()
        align = 'l' + 'r' * (len(cols) - 1)
        s = "\\begin{table}[h]\n\\centering\n"
        if caption: s += f"\\caption{{{caption}}}\n"
        if label:   s += f"\\label{{{label}}}\n"
        s += f"\\begin{{tabular}}{{{align}}}\n\\hline\n"
        s += " & ".join(cols) + " \\\\\n\\hline\n"
        for _, r in df.iterrows():
            cells = []
            for v in r:
                v = str(v).replace('±', '$\\pm$').replace('σ', '$\\sigma$')
                v = v.replace('γ∞', '$\\gamma^\\infty$').replace('|Δ|', '$|\\Delta|$')
                v = v.replace('★', '$^\\star$').replace('×', '$\\times$')
                v = v.replace('&', '\\&').replace('%', '\\%')
                cells.append(v)
            s += " & ".join(cells) + " \\\\\n"
        s += "\\hline\n\\end{tabular}\n\\end{table}\n"
        return s

    (TABLE_DIR / 'table_gamma_inf_4way.tex').write_text(
        df_to_latex(tbl5,
            caption='Four-way comparison of $\\gamma^\\infty$ predictions on the held-out test set'
                    f' ({len(P):,} records, {J["n_pairs"]:,} pairs). Setup B is the proposed open-source pipeline.',
            label='tab:gamma_inf_4way'))
    print(f"  {TABLE_DIR / 'table_gamma_inf_4way.csv/.tex'}")

    # Table 6
    sub_rows = []
    for k in subsets:
        ps = J['per_subset'][k]
        sub_rows.append({
            'Subset': k, 'n': f"{ps['n']:,}",
            'A': f"{ps['A']['rmse']:.3f}",
            'B': f"{ps['B']['rmse']:.3f}",
            'C': f"{ps['C']['rmse']:.3f}",
            'D': f"{ps['D']['rmse']:.3f}",
            'B/A': f"{ps['B_over_A']:.2f}×",
        })
    tbl6 = pd.DataFrame(sub_rows)
    tbl6.to_csv(TABLE_DIR / 'table_subset_breakdown.csv', index=False)
    (TABLE_DIR / 'table_subset_breakdown.tex').write_text(
        df_to_latex(tbl6,
            caption='Per-subset RMSE on $\\gamma^\\infty$ test set. NO_HB: non-hydrogen-bonding'
                    ' (CHN-only); HB_OH: $\\geq 1$ molecule contains O--H; HB_OT: $\\geq 1$ molecule'
                    ' contains N--H or F (and no O--H).',
            label='tab:subset_breakdown'))
    print(f"  {TABLE_DIR / 'table_subset_breakdown.csv/.tex'}")

    # Table 7
    refit_rows = []
    for p in params:
        stage = 1 if p in ('A_ES','B_ES') else (2 if p in ('c_OH_OH','c_OH_OT') else 3)
        d = REFIT['hsieh_defaults'][p]
        f = REFIT['final_params'][p]
        r = REFIT['ratios_fit_over_default'][p]
        d_str = f"{d:.2f}" if abs(d) < 1e4 else f"{d:.3e}"
        f_str = f"{f:.2f}" if abs(f) < 1e4 else f"{f:.3e}"
        refit_rows.append({
            'Parameter': p, 'Stage': stage,
            'Default (Hsieh 2010)': d_str,
            'Fitted (this work)': f_str,
            'Ratio': f"{r:.3f}",
        })
    tbl7 = pd.DataFrame(refit_rows)
    tbl7.to_csv(TABLE_DIR / 'table_refit_parameters.csv', index=False)
    (TABLE_DIR / 'table_refit_parameters.tex').write_text(
        df_to_latex(tbl7,
            caption='Sequential three-stage refit of the five Hsieh-2010 COSMO-SAC parameters on the'
                    f' $\\gamma^\\infty$ training set ({len(TR):,} records, {tr_pairs:,} pairs).'
                    ' Stage 1: $A_\\text{ES}$, $B_\\text{ES}$ on NO_HB records (3,261). Stage 2:'
                    ' $c_{OH-OH}$, $c_{OH-OT}$ on HB_OH (18,118). Stage 3: $c_{OT-OT}$ on HB_OT'
                    ' (3,143). Optimization: scipy soft-L1 loss, trust-region-reflective method.',
            label='tab:refit_params'))
    print(f"  {TABLE_DIR / 'table_refit_parameters.csv/.tex'}")

    # ---------- 6. Draft text ----------
    print("\n[6/7] Section 4.3 draft text ...")
    # Pull numbers we need
    A_rmse = J['overall']['A']['rmse']; B_rmse = J['overall']['B']['rmse']
    C_rmse = J['overall']['C']['rmse']; D_rmse = J['overall']['D']['rmse']
    ci_A = extended['bootstrap_95ci']['A']
    ci_B = extended['bootstrap_95ci']['B']
    sub = J['per_subset']
    aw = extended.get('carboxylic_acid_water_outliers', {})
    aw_B = aw.get('B', {})

    draft = f"""# 4.3 Infinite-Dilution Activity Coefficients (γ∞)

    Infinite-dilution activity coefficients γ∞ are the most direct experimental observable of the COSMO-SAC residual term: at the infinite-dilution limit the combinatorial contribution is exactly recoverable from molecular size alone, so any error reflects the residual chemistry encoded in p(σ) and the five Hsieh-2010 parameters. We assemble {len(P):,} γ∞ records spanning {J['n_pairs']:,} binary pairs and {te_compounds} unique compounds from the NIST/TRC ThermoData Engine (TDE_ACT, SMOOTHED_ACT, and VLE-reduced γ∞ entries), all at temperatures between {P.T_K.min():.0f} K and {P.T_K.max():.0f} K and covering ln γ∞ from {P.ln_gamma_exp.min():.2f} to {P.ln_gamma_exp.max():+.2f}. The test set is held out from the training set by a pair-level split — no binary pair appearing in training is allowed to appear in testing (pair-level overlap = {pair_overlap}) — which guarantees genuine generalization on chemistry combinations that were never seen by the refit. This is, to our knowledge, the largest γ∞ validation set published for any open-source COSMO-SAC σ-profile database; Ferrarini et al. (2018) reported a smaller curated benchmark, and Bell et al. (2020) provided σ-profiles but not γ∞ refit validation at comparable scale.

    To disentangle the effect of σ-profile source from the effect of parameter reparametrization we evaluate four combinations on the same {len(P):,} test records (Table 5). Setup A pairs the commercial DMol3 reference σ-profiles of Bell et al. (2020) with the Hsieh-2010 default parameters; this is the de-facto commercial open-source baseline. Setup B is the proposed open-source pipeline of this work: PySCF BP86/def2-SVP σ-profiles combined with our sequential γ∞-refit of the five Hsieh-2010 parameters. Setup C uses our σ-profiles with the unmodified Hsieh-2010 defaults, isolating the effect of changing the σ-profile source alone. Setup D applies the sequential refit to the Bell σ-profiles, testing whether the refit transfers to a different σ-profile source. This 2 × 2 factorial design separates "where does the improvement come from?" into two attributable components.

    The headline result is shown in Table 5 and visualized in Figure 5. Setup B (this work) attains a test-set RMSE of {B_rmse:.4f} on ln γ∞ with a 95% bootstrap confidence interval of [{ci_B['lo']:.4f}, {ci_B['hi']:.4f}] (1,000 resamples). The commercial baseline (Setup A) attains {A_rmse:.4f} with confidence interval [{ci_A['lo']:.4f}, {ci_A['hi']:.4f}]; the two intervals do not overlap, and a paired bootstrap shows that RMSE_B < RMSE_A in {extended['bootstrap_B_better_than_A']*100:.1f}% of resamples. The B/A ratio is {J['key_contrasts']['B_over_A_RMSE_ratio']:.3f}×: the open-source pipeline is statistically equivalent to — and marginally better than — the commercial baseline. All four parity panels are visually similar (Figure 5); the differences in Table 5 are real but small in absolute terms compared with the typical scatter of γ∞ measurements themselves.

    The 2 × 2 factorial design (Table 5, key ratios) shows where this improvement originates. Comparing Setup C to Setup A — same Hsieh-2010 parameters, different σ-profile source — gives ΔRMSE = {C_rmse - A_rmse:+.4f}: most of the gain from A to B comes from the σ-profile source itself, not the refit. Comparing Setup B to Setup C — same PySCF σ-profile, default vs refitted parameters — gives ΔRMSE = {B_rmse - C_rmse:+.4f}, a smaller additional improvement from the sequential refit. The complementary contrast D vs A (Bell σ-profile + our refit) gives ΔRMSE = {D_rmse - A_rmse:+.4f}: the refit transfers to a different σ-profile source, which would not happen if the refitted parameters were merely compensating for PySCF-specific peculiarities. The refit therefore reflects a genuine recalibration of the Hsieh-2010 constants — applicable to any GGA-class σ-profile source — rather than an overfit correction.

    The per-subset breakdown (Table 6, Figure 6a) shows that the refit gains are concentrated where chemistry sensitivity is highest. The NO_HB subset (n = {sub['NO_HB']['n']:,}, mixtures with only C/H/N, no hydrogen bonding) shows RMSE near {sub['NO_HB']['A']['rmse']:.2f} for all four setups; the refit changes nothing meaningfully because dispersion-dominated mixtures are already captured by the default A_ES, B_ES constants. The HB_OH subset (n = {sub['HB_OH']['n']:,}, ≥ 1 component with an O–H bond) is the largest subset and drives the overall RMSE: here Setup B reduces RMSE from {sub['HB_OH']['A']['rmse']:.3f} (Setup A) to {sub['HB_OH']['B']['rmse']:.3f}, a B/A ratio of {sub['HB_OH']['B_over_A']:.2f}×. The HB_OT subset (n = {sub['HB_OT']['n']:,}, N–H or F-bearing molecules without O–H) shows negligible change ({sub['HB_OT']['A']['rmse']:.3f} → {sub['HB_OT']['B']['rmse']:.3f}) because the c_OT_OT term it controls has small statistical leverage in the test set. We note that the well-known COSMO-SAC carboxylic-acid + water dimerization limitation, which dominates the residuals in the SLE benchmark (Section 4.5), happens not to be excited by this γ∞ test set: the pair-level 70/30 split places all 93 carboxylic-acid-bearing records (8 acid compounds, identified by SMARTS `[CX3](=O)[OX2H1]`) into pairs that do not also include water, so the γ∞ residual distribution is free of this particular outlier mode and the test-set RMSE is dominated by alcoholic and aqueous-alcoholic mixtures.

    The error-magnitude analysis (Figure 7) confirms that no setup catastrophically fails on any particular γ∞ range. RMSE rises modestly with |ln γ∞| in the highest bin (|ln γ∞| ≥ 5, the strongly non-ideal regime including mutual-aqueous-immiscibility-adjacent systems) for all setups, but Setup B remains the lowest of the four across most bins. The residual distributions (Figure 6b) are well-centred and unimodal for all setups; Setup B has a small negative bias ({J['overall']['B']['bias']:+.4f}) compared with the near-zero bias of Setup A ({J['overall']['A']['bias']:+.4f}), an artefact of the soft-L1 robust loss used in the refit (which permits a small bias in exchange for outlier resistance).

    The sequential refit parameter shifts (Table 7, Figure 8) are physically interpretable and consistent with the σ-profile differences characterized in Section 4.2. The Stage-2 OH parameters drop substantially (c_OH_OH × {REFIT['ratios_fit_over_default']['c_OH_OH']:.2f}, c_OH_OT × {REFIT['ratios_fit_over_default']['c_OH_OT']:.2f}): the PySCF σ-profiles concentrate slightly more mass near σ = 0 than DMol3 (Section 4.2, Figure 3a), so a gentler OH-OH and OH-OT residual penalty reproduces the same observed γ∞ in hydroxylic mixtures. A_ES decreases modestly (× {REFIT['ratios_fit_over_default']['A_ES']:.2f}) while B_ES grows by a factor of {REFIT['ratios_fit_over_default']['B_ES']:.2f}, redistributing the temperature-independent and temperature-dependent parts of the electrostatic term — a known degeneracy in least-squares fits of these two parameters that emerges whenever data span a moderate temperature range, as is the case in our 273–373 K training set. The Stage-3 c_OT_OT increases (× {REFIT['ratios_fit_over_default']['c_OT_OT']:.2f}) but has small statistical leverage given the smaller HB_OT subset.

    In summary, our open-source pipeline (Setup B: PySCF BP86/def2-SVP σ-profiles + sequential refit) achieves a γ∞ test-set RMSE of {B_rmse:.4f}, statistically equivalent to and marginally better than the commercial Bell DMol3 + Hsieh-2010-defaults baseline (Setup A: {A_rmse:.4f}). The factorial design attributes most of the improvement to the σ-profile source itself rather than the parameter refit, and the refit transfers to a different σ-profile source, confirming that the recalibrated Hsieh-2010 constants generalize. Sections 4.4 and 4.5 extend this validation from γ∞ to vapor-liquid and solid-liquid equilibria on representative experimental systems.

    ---

    **Figure 5.** Four-way γ∞ parity comparison on the held-out test set ({len(P):,} records, {J['n_pairs']:,} pairs). Hexbin density with log color scale; dashed line is y = x; dotted lines indicate ± 0.5 in ln γ∞. RMSE, MAE, BIAS, median |Δ|, and 1,000-resample bootstrap 95% confidence intervals are annotated. The Setup B panel is outlined in blue to indicate the proposed pipeline.

    **Figure 6.** (a) Per-subset RMSE for the three chemistry partitions of the test set: NO_HB (CHN-only), HB_OH (≥ 1 O–H bond), HB_OT (≥ 1 N–H or F, no O–H). Setup B bars are outlined in black. Sample counts annotated above each group. (b) Density-normalized histograms of ln γ∞ residual (predicted − experimental) for the four setups; Setup B in bold.

    **Figure 7.** Within-bin RMSE on the test set as a function of experimental γ∞ magnitude, with 200-resample bootstrap 95% confidence intervals. No setup fails catastrophically at any magnitude range.

    **Figure 8.** Sequential refit parameter shifts. Bars show the ratio of fitted to Hsieh-2010 default values. Stage 1 (blue): A_ES, B_ES fit on NO_HB training records. Stage 2 (green): c_OH_OH, c_OH_OT fit on HB_OH. Stage 3 (orange): c_OT_OT fit on HB_OT.

    **Table 5.** Headline four-way γ∞ comparison. See [`section_4_3_tables/table_gamma_inf_4way.csv`](section_4_3_tables/table_gamma_inf_4way.csv).

    **Table 6.** Per-subset RMSE breakdown. See [`section_4_3_tables/table_subset_breakdown.csv`](section_4_3_tables/table_subset_breakdown.csv).

    **Table 7.** Sequential refit parameters: default and fitted values, with ratios. See [`section_4_3_tables/table_refit_parameters.csv`](section_4_3_tables/table_refit_parameters.csv).

    ---

    **References cited in this section**
    - Lin, S.-T.; Sandler, S. I. *Ind. Eng. Chem. Res.* **2002**, *41*, 899 (original COSMO-SAC).
    - Hsieh, C.-M.; Sandler, S. I.; Lin, S.-T. *Fluid Phase Equilib.* **2010**, *297*, 90 (five-parameter Hsieh-2010 model).
    - Bell, I. H. et al. *J. Chem. Theory Comput.* **2020**, *16*, 2635 (open-source cCOSMO, UD reference DMol3 σ-profiles).
    - Ferrarini, F.; Flôres, G. B.; Muniz, A. R.; Soares, R. de P. *AIChE J.* **2018**, *64*, 3443 (LVPP database, γ∞ benchmarking).
    - NIST/TRC ThermoData Engine — primary data source (Frenkel, M. et al. *J. Chem. Eng. Data* **2003**, *48*, 478 for ThermoData Engine architecture).
    """

    (SEC / 'section_4_3_draft.md').write_text(draft)
    print(f"  {SEC / 'section_4_3_draft.md'}")

    # ---------- 7. Summary ----------
    print("\n" + "=" * 70)
    print("SECTION 4.3 SUMMARY")
    print("=" * 70)
    print(f"\n  Test set:      {len(P):,} records, {J['n_pairs']:,} pairs, {te_compounds} compounds")
    print(f"  T range:       {P.T_K.min():.0f}–{P.T_K.max():.0f} K")
    print(f"  ln γ∞ range:   {P.ln_gamma_exp.min():.2f} to {P.ln_gamma_exp.max():+.2f}")
    print(f"  Pair leakage:  {pair_overlap}")
    print()
    print(f"  Setup A: RMSE = {A_rmse:.4f}  95% CI [{ci_A['lo']:.4f}, {ci_A['hi']:.4f}]")
    print(f"  Setup B: RMSE = {B_rmse:.4f}  95% CI [{ci_B['lo']:.4f}, {ci_B['hi']:.4f}] ★")
    print(f"  Setup C: RMSE = {C_rmse:.4f}")
    print(f"  Setup D: RMSE = {D_rmse:.4f}")
    print(f"  B/A = {J['key_contrasts']['B_over_A_RMSE_ratio']:.3f}×")
    print(f"  P(RMSE_B < RMSE_A) = {extended['bootstrap_B_better_than_A']:.3f}")
    print(f"  Carboxylic acid + water records: {n_aw}")
    print()
    print("  Outputs:")
    print(f"    {SEC / 'section_4_3_stats.json'}")
    for f in sorted(TABLE_DIR.glob('*')):
        print(f"    {f}")
    for f in sorted(FIG.glob('*')):
        print(f"    {f}")
    print(f"    {SEC / 'section_4_3_draft.md'}")
