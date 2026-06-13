#!/usr/bin/env python
"""Section 4.5 — SLE: extended stats, tables, polished figures, draft."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
SLE  = ROOT / 'refit_data/sle_evaluation'
SEC  = ROOT / 'paper_materials/section_4_5'
TBL  = SEC / 'section_4_5_tables'
FIG  = ROOT / 'figures/section_4_5'


if __name__ == "__main__":
    for p in [SEC, TBL, FIG]: p.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Section 4.5 — SLE 4-way validation")
    print("=" * 70)

    # ---------- 1. Load existing ----------
    print("\n[1/6] Loading existing SLE results ...")
    J = json.load(open(SLE / 'sle_summary_v3.json'))
    M = pd.read_csv(SLE / 'sle_metrics_v3.csv')
    curves = pd.read_parquet(SLE / 'sle_curves_v3.parquet')
    exp = pd.read_parquet(SLE / 'sle_experimental_v3.parquet')

    n_pairs = M.groupby(['solute','solvent']).size().shape[0]
    print(f"  metrics CSV rows: {len(M)}  → {n_pairs} unique (solute, solvent) pairs × 4 setups")
    print(f"  curves: {len(curves):,} points  (solute={int((curves.branch=='solute').sum()):,}, solvent={int((curves.branch=='solvent').sum()):,})")
    print(f"  experimental: {len(exp):,} records")
    # Sanity check per-solute medians
    print(f"\n  Per-solute medians (verify against prompt-supplied table):")
    for r in J['per_solute']:
        print(f"    {r['solute']:<14}  A={r['A_median']:.3f}  B={r['B_median']:.3f}  "
              f"C={r['C_median']:.3f}  D={r['D_median']:.3f}  B/A={r['B_over_A']:.3f}")

    # ---------- 2. Pair list + extended pair stats ----------
    print("\n[2/6] Pair list + pair-level B/A classification ...")
    pivot = M.pivot_table(index=['solute','solvent','family'], columns='setup',
                          values='rmse_log10').reset_index()
    pivot.columns.name = None
    pivot['n_exp'] = M.groupby(['solute','solvent']).n_exp.first().values
    pivot['B_over_A'] = pivot['B'] / pivot['A']
    pivot['B_class'] = pd.cut(pivot['B_over_A'],
                               bins=[0, 0.9, 1.1, np.inf],
                               labels=['B improves', 'B equivalent', 'B worsens'])

    # Save pair list CSV
    pair_list = pivot[['solute', 'solvent', 'family', 'n_exp']].copy()
    pair_list['source'] = 'NIST/TRC ThermoData Engine'
    pair_list.to_csv(SEC / 'pair_list.csv', index=False)
    print(f"  Saved pair list: {SEC / 'pair_list.csv'}  ({len(pair_list)} pairs)")

    # Per-class counts
    class_counts = pivot['B_class'].value_counts().to_dict()
    class_counts = {str(k): int(v) for k, v in class_counts.items()}
    print(f"  Pair-level B/A classification:")
    for k in ['B improves', 'B equivalent', 'B worsens']:
        print(f"    {k}: {class_counts.get(k, 0)} / {len(pivot)}")

    # ---------- 3. Carboxylic-acid + water sub-analysis ----------
    print("\n[3/6] Carboxylic-acid + water sub-analysis ...")
    # Our benchmark has only one carboxylic acid solute (benzoic acid)
    acid_water = pivot[(pivot.solute == 'benzoic acid') & (pivot.solvent == 'water')]
    acid_solvent_breakdown = []
    for _, r in pivot[pivot.solute == 'benzoic acid'].iterrows():
        acid_solvent_breakdown.append({
            'solvent': r['solvent'], 'n_exp': int(r['n_exp']),
            'A': float(r['A']), 'B': float(r['B']), 'C': float(r['C']), 'D': float(r['D']),
            'B_over_A': float(r['B_over_A']),
        })
    print(f"  benzoic acid pairs ({len(acid_solvent_breakdown)}):")
    for d in acid_solvent_breakdown:
        print(f"    {d['solvent']:<14} n={d['n_exp']:>3}  A={d['A']:.3f}  B={d['B']:.3f}  "
              f"C={d['C']:.3f}  D={d['D']:.3f}  B/A={d['B_over_A']:.2f}×")

    # ---------- 4. Aggregate per-solute (verify against existing) ----------
    print("\n[4/6] Aggregate per-solute (median + mean) ...")
    per_solute = []
    for sol in ['naphthalene', 'anthracene', 'benzoic acid', 'paracetamol', 'urea', 'phenol']:
        sub = pivot[pivot.solute == sol]
        if not len(sub): continue
        fam = sub.family.iloc[0]
        n_solvents = int(len(sub))
        n_records = int(sub['n_exp'].sum())
        rec = {'solute': sol, 'family': fam, 'n_solvents': n_solvents, 'n_records': n_records}
        for s in 'ABCD':
            rec[f'{s}_median'] = float(sub[s].median())
            rec[f'{s}_mean']   = float(sub[s].mean())
        rec['B_over_A_median'] = rec['B_median'] / rec['A_median']
        per_solute.append(rec)

    # Overall medians/means
    all_metrics = pivot[['A','B','C','D']]
    overall = {
        'n_pairs_total': len(pivot),
        'n_records_total': int(pivot['n_exp'].sum()),
        'median': {s: float(pivot[s].median()) for s in 'ABCD'},
        'mean':   {s: float(pivot[s].mean())   for s in 'ABCD'},
        'B_over_A_median': float(pivot['B'].median() / pivot['A'].median()),
    }
    print(f"  Overall (across {len(pivot)} pairs):")
    for s in 'ABCD':
        print(f"    {s}:  median = {overall['median'][s]:.3f}   mean = {overall['mean'][s]:.3f}")
    print(f"  B/A on medians = {overall['B_over_A_median']:.3f}")

    # ---------- 5. Consolidated JSON ----------
    print("\n[5/6] Writing JSON ...")
    stats = {
        'methodology': {
            'equation': 'ln(x_sat × γ_sat) = −ΔH_fus/R × (1/T − 1/T_m)  (Schröder–van Laar)',
            'solver': 'Damped Picard iteration (max 80 iter), tol 1e-6',
            'metric': 'RMSE of log10(x_sat) on the solute branch at experimental T',
            'aggregation': 'Median per solute (headline); mean reported alongside.',
            'note': 'Both solute and solvent crystallizing branches computed → V-shape eutectic phase diagrams.',
        },
        'test_set': {
            'n_solutes': 6,
            'n_solvents_curated': 21,
            'n_pairs': len(pivot),
            'n_experimental_records': int(pivot['n_exp'].sum()),
            'n_curve_points_total': int(len(curves)),
            'n_curve_points_solute_branch':  int((curves.branch == 'solute').sum()),
            'n_curve_points_solvent_branch': int((curves.branch == 'solvent').sum()),
            'solutes': [
                {'name': 'naphthalene',  'family': 'PAH'},
                {'name': 'anthracene',   'family': 'PAH'},
                {'name': 'benzoic acid', 'family': 'Acid'},
                {'name': 'paracetamol',  'family': 'Pharma'},
                {'name': 'urea',         'family': 'Other'},
                {'name': 'phenol',       'family': 'Phenol'},
            ],
        },
        'overall': overall,
        'per_solute': per_solute,
        'per_pair_rmse_log10': pivot.drop(columns='B_class').to_dict('records'),
        'pair_level_classification_B_vs_A': class_counts,
        'carboxylic_acid_water_outlier': {
            'solute_name': 'benzoic acid',
            'pairs': acid_solvent_breakdown,
            'B_over_A_for_water_solvent':
                float(acid_water['B_over_A'].iloc[0]) if len(acid_water) else None,
            'discussion': ('Carboxylic acids dimerize in aqueous solution (Hsieh, Sandler, Lin 2010 explicitly flag this;'
                            ' Hsieh et al. 2014 proposed COSMO-SAC-dsp to address it). The Hsieh-2010 model assumes monomeric'
                            ' solutes; the dimerization equilibrium is absent from the framework. Affects both A and B in'
                            ' absolute terms; the γ∞-trained refit moves parameters in a direction that amplifies the'
                            ' systematic error for benzoic acid in water specifically (B/A ratio ~5.9× on median RMSE).'),
        },
    }
    with open(SEC / 'section_4_5_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  {SEC / 'section_4_5_stats.json'}")

    # ---------- 6. Tables ----------
    print("\n[6/6] Tables + figures ...")

    # Table 10 — per-solute summary
    def fmt(x): return f"{x:.3f}" if isinstance(x, float) else str(x)
    t10_rows = []
    for ps in per_solute:
        t10_rows.append({
            'Solute':      ps['solute'],
            'Family':      ps['family'],
            'n_solvents':  ps['n_solvents'],
            'n_records':   ps['n_records'],
            'A':           fmt(ps['A_median']),
            'B ★':         fmt(ps['B_median']),
            'C':           fmt(ps['C_median']),
            'D':           fmt(ps['D_median']),
            'B/A':         f"{ps['B_over_A_median']:.2f}×",
        })
    t10_rows.append({
        'Solute': '—  MEDIAN (across 6)', 'Family': '', 'n_solvents': '', 'n_records': '',
        'A': fmt(overall['median']['A']),
        'B ★': fmt(overall['median']['B']),
        'C': fmt(overall['median']['C']),
        'D': fmt(overall['median']['D']),
        'B/A': f"{overall['B_over_A_median']:.2f}×",
    })
    t10_rows.append({
        'Solute': '—  MEAN (across 6)', 'Family': '', 'n_solvents': '', 'n_records': '',
        'A': fmt(overall['mean']['A']),
        'B ★': fmt(overall['mean']['B']),
        'C': fmt(overall['mean']['C']),
        'D': fmt(overall['mean']['D']),
        'B/A': '',
    })
    t10 = pd.DataFrame(t10_rows)
    t10.to_csv(TBL / 'table_sle_per_solute.csv', index=False)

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
                v = (str(v).replace('±', '$\\pm$').replace('★', '$^\\star$')
                           .replace('×', '$\\times$').replace('&', '\\&')
                           .replace('%', '\\%').replace('γ∞', '$\\gamma^\\infty$')
                           .replace('σ', '$\\sigma$').replace('—', '--').replace('−', '$-$'))
                cells.append(v)
            s += " & ".join(cells) + " \\\\\n"
        s += "\\hline\n\\end{tabular}\n\\end{table}\n"
        return s

    (TBL / 'table_sle_per_solute.tex').write_text(
        df_to_latex(t10,
            caption='Per-solute SLE performance: median RMSE on log10(x\\textsubscript{sat})'
                    ' across pairs, plus across-solute median and mean. Setup B is the proposed'
                    ' open-source pipeline (PySCF $\\sigma$-profile + sequential refit).'
                    ' Median is the headline metric; the mean is dominated by the carboxylic-acid +'
                    ' water dimerization outlier (benzoic acid), a known COSMO-SAC limitation.',
            label='tab:sle_per_solute'))
    print(f"  {TBL / 'table_sle_per_solute.csv/.tex'}")

    # Table 11 — per-pair (SI)
    t11 = pivot[['solute','solvent','family','n_exp','A','B','C','D']].copy()
    t11.columns = ['Solute', 'Solvent', 'Family', 'n_exp', 'A', 'B ★', 'C', 'D']
    for col in ['A', 'B ★', 'C', 'D']:
        t11[col] = t11[col].map(lambda x: f"{x:.3f}")
    t11.to_csv(TBL / 'table_sle_per_pair_SI.csv', index=False)
    (TBL / 'table_sle_per_pair_SI.tex').write_text(
        df_to_latex(t11,
            caption=f'Per-pair RMSE on log10(x\\textsubscript{{sat}}) for all {len(pivot)} '
                    '(solute, solvent) pairs across the four setups.',
            label='tab:sle_per_pair'))
    print(f"  {TBL / 'table_sle_per_pair_SI.csv/.tex'}")

    # ---------- Figures ----------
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
    LS  = {'A': '--', 'B': '-', 'C': ':', 'D': '-.'}
    LW  = {'A': 1.6, 'B': 2.2, 'C': 1.5, 'D': 1.5}
    LBL = {'A': 'Setup A: Bell + Hsieh', 'B': 'Setup B: Our + Refit ★',
           'C': 'Setup C: Our + Hsieh',  'D': 'Setup D: Bell + Refit'}

    # Main figure: 6-panel A vs B
    print("\n  Figure 12 (main, polished): 6-panel A vs B ...")
    main_pairs = [
        ('naphthalene',  'water',       'PAH'),
        ('anthracene',   'n-heptane',   'PAH'),
        ('benzoic acid', 'water',       'Acid'),
        ('paracetamol',  'toluene',     'Pharma'),
        ('urea',         'water',       'Other'),
        ('phenol',       'cyclohexane', 'Phenol'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for i, (sol, slv, fam) in enumerate(main_pairs):
        ax = axes.flat[i]
        for setup in ['A', 'B']:
            for branch in ['solute', 'solvent']:
                c = curves[(curves.solute == sol) & (curves.solvent == slv) &
                           (curves.setup == setup) & (curves.branch == branch)].sort_values('T_K')
                if not len(c): continue
                lbl = (LBL[setup] if branch == 'solute' else None)
                ax.plot(c['x_solute'], c['T_K'],
                        color=COL[setup], ls=LS[setup], lw=LW[setup], label=lbl)
        e = exp[(exp.solute == sol) & (exp.solvent == slv)]
        if len(e):
            ax.scatter(e['x_solute'], e['T_K'], c='black', s=25, zorder=5,
                       edgecolor='white', linewidth=0.4,
                       label=f"NIST exp (n={len(e)})")
        # Annotate per-pair RMSE
        pr = pivot[(pivot.solute == sol) & (pivot.solvent == slv)]
        if len(pr):
            rA, rB = float(pr.A.iloc[0]), float(pr.B.iloc[0])
            ax.text(0.04, 0.96,
                    f"RMSE log10(x):\nA = {rA:.3f}\nB = {rB:.3f}\nB/A = {rB/rA:.2f}×",
                    transform=ax.transAxes, va='top', ha='left',
                    fontsize=9, family='monospace',
                    bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.9, edgecolor='gray'))
        ax.set_xlim(0, 1)
        ax.set_xlabel(f'$x_{{solute}}$  ({sol})')
        ax.set_ylabel('T [K]')
        ax.set_title(f'{sol} in {slv}  ({fam})', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.text(-0.10, 1.05, f'({chr(ord("a")+i)})', transform=ax.transAxes,
                fontsize=12, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8.5)
    fig.suptitle('SLE V-shape phase diagrams — Setup B (this work) vs Setup A (commercial reference)\n'
                 'Both solute and solvent crystallizing branches shown',
                 fontsize=12, fontweight='bold', y=1.005)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_sle_main.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_sle_main.png/.pdf'}")

    # SI figure: 6 solutes × max 4 solvents grid, all 4 setups
    print("  Figure 13 (SI, polished): 6×4 grid all 4 setups ...")
    solute_solvents = {sol: pivot[pivot.solute == sol].solvent.tolist()
                       for sol in ['naphthalene','anthracene','benzoic acid','paracetamol','urea','phenol']}
    max_cols = max(len(s) for s in solute_solvents.values())  # 4
    fig, axes = plt.subplots(6, max_cols, figsize=(5.2 * max_cols, 5.0 * 6))
    solutes = ['naphthalene','anthracene','benzoic acid','paracetamol','urea','phenol']
    for i, sol in enumerate(solutes):
        solvs = solute_solvents[sol]
        fam = pivot[pivot.solute == sol].family.iloc[0]
        for j in range(max_cols):
            ax = axes[i, j]
            if j >= len(solvs):
                ax.axis('off'); continue
            slv = solvs[j]
            for setup in 'ABCD':
                for branch in ['solute', 'solvent']:
                    c = curves[(curves.solute == sol) & (curves.solvent == slv) &
                               (curves.setup == setup) & (curves.branch == branch)].sort_values('T_K')
                    if not len(c): continue
                    lbl = (LBL[setup] if (i == 0 and j == 0 and branch == 'solute') else None)
                    ax.plot(c['x_solute'], c['T_K'],
                            color=COL[setup], ls=LS[setup], lw=LW[setup], label=lbl)
            e = exp[(exp.solute == sol) & (exp.solvent == slv)]
            if len(e):
                ax.scatter(e['x_solute'], e['T_K'], c='black', s=14, zorder=5,
                           edgecolor='white', linewidth=0.3)
            pr = pivot[(pivot.solute == sol) & (pivot.solvent == slv)]
            if len(pr):
                rA, rB = float(pr.A.iloc[0]), float(pr.B.iloc[0])
                ax.text(0.04, 0.96,
                        f"A={rA:.2f}\nB={rB:.2f}",
                        transform=ax.transAxes, va='top', ha='left',
                        fontsize=8, family='monospace',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.85, edgecolor='lightgray'))
            ax.set_xlim(0, 1)
            ax.set_xlabel('$x_{solute}$', fontsize=9)
            ax.set_ylabel('T [K]', fontsize=9)
            ax.set_title(f'{sol} in {slv}  ({fam})', fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=8)
            if i == 0 and j == 0:
                ax.legend(loc='lower right', fontsize=8.5)
    fig.suptitle('SLE 4-way V-shape phase diagrams — all 22 (solute, solvent) pairs',
                 fontsize=14, fontweight='bold', y=1.001)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_sle_SI_4way.{ext}', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_sle_SI_4way.png/.pdf'}")

    # Figure 14: per-solute RMSE bar chart
    print("  Figure 14: per-solute RMSE bar chart ...")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    solute_labels = [ps['solute'] for ps in per_solute]
    x = np.arange(len(solute_labels) + 1)  # 6 solutes + overall median
    width = 0.2
    for i, s in enumerate('ABCD'):
        vals = [ps[f'{s}_median'] for ps in per_solute] + [overall['median'][s]]
        bars = ax.bar(x + (i - 1.5) * width, vals, width,
                      color=COL[s], label=f'Setup {s}',
                      edgecolor='black' if s == 'B' else 'none',
                      linewidth=1.8 if s == 'B' else 0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.02, f'{v:.2f}',
                    ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold' if s == 'B' else 'normal')
    labels = solute_labels + ['MEDIAN\n(across 6)']
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('Median RMSE  log10($x_{sat}$)')
    # Annotate benzoic acid bar
    idx_bz = solute_labels.index('benzoic acid')
    ymax = max(max(ps[f'{s}_median'] for s in 'ABCD' for ps in per_solute),
               max(overall['median'].values()))
    ax.set_ylim(0, ymax * 1.25)
    ax.annotate('★ known COSMO-SAC limitation\n(carboxylic-acid + water\n dimerization)',
                xy=(idx_bz + 0.5 * width, per_solute[idx_bz]['B_median']),
                xytext=(idx_bz - 0.3, ymax * 1.05),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.3),
                fontsize=9, color='darkred', ha='left', va='top')
    ax.legend(loc='upper right', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Per-solute median RMSE log10($x_{sat}$): 4-way SLE comparison', fontsize=11)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_sle_per_solute_rmse.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_sle_per_solute_rmse.png/.pdf'}")

    # ---------- Summary ----------
    print("\n" + "=" * 70)
    print("SECTION 4.5 SUMMARY")
    print("=" * 70)
    print(f"\n  Pairs: {len(pivot)}, total experimental records: {int(pivot['n_exp'].sum())}")
    print(f"\n  Median RMSE log10(x_sat):  A={overall['median']['A']:.3f}  "
          f"B={overall['median']['B']:.3f} ★  C={overall['median']['C']:.3f}  "
          f"D={overall['median']['D']:.3f}")
    print(f"  Mean   RMSE log10(x_sat):  A={overall['mean']['A']:.3f}  "
          f"B={overall['mean']['B']:.3f}    C={overall['mean']['C']:.3f}  "
          f"D={overall['mean']['D']:.3f}")
    print(f"  B/A on medians = {overall['B_over_A_median']:.3f}  (B is "
          f"{(1-overall['B_over_A_median'])*100:.0f}% lower)")
    print(f"\n  Pair-level B/A classification:")
    for k in ['B improves', 'B equivalent', 'B worsens']:
        print(f"    {k}: {class_counts.get(k, 0)} / {len(pivot)}")
    print(f"\n  Carboxylic-acid (benzoic acid) + water pair:")
    bzw = pivot[(pivot.solute == 'benzoic acid') & (pivot.solvent == 'water')]
    if len(bzw):
        r = bzw.iloc[0]
        print(f"    A={r['A']:.3f}  B={r['B']:.3f}  C={r['C']:.3f}  D={r['D']:.3f}  B/A={r['B_over_A']:.2f}×")
    print(f"\n  Outputs:")
    print(f"    {SEC / 'section_4_5_stats.json'}")
    print(f"    {SEC / 'pair_list.csv'}")
    for f in sorted(TBL.glob('*')): print(f"    {f}")
    for f in sorted(FIG.glob('*')): print(f"    {f}")
