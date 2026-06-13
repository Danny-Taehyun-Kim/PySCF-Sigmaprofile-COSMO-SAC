#!/usr/bin/env python
"""Phase C-5 Step 5b: SLE solubility T-x curves for 6 solutes × 4 solvents × 4 setups."""
import sys, json, time, os
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/build')
import cCOSMO
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
PYSCF_SIGMA_DIR  = ROOT / 'sigma_profiles/main'
BELL_COMPLIST    = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/complist.txt')
BELL_SIGMA_DIR   = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/sigma3/')
OUT = ROOT / 'refit_data/sle_evaluation'
FIG = ROOT / 'figures/sle'


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)

    with open(ROOT / 'refit_data/refit_results/sequential_final_params.json') as f:
        final = json.load(f)
    PARAMS_REFIT   = final['final_params']
    PARAMS_DEFAULT = final['hsieh_defaults']

    with open(OUT / 'mp_hfus_lookup.json') as f:
        mp_lookup = json.load(f)

    print("=" * 70)
    print("Phase C-5 Step 5b: SLE Solubility + T-x Plots")
    print("=" * 70)

    SOLUTES = [
        ('91-20-3',  'naphthalene',  'PAH'),
        ('120-12-7', 'anthracene',   'PAH'),
        ('65-85-0',  'benzoic acid', 'Acid'),
        ('103-90-2', 'paracetamol',  'Pharma'),
        ('57-13-6',  'urea',         'Other'),
        ('108-95-2', 'phenol',       'Phenol'),
    ]

    SOLVENT_NAMES = {
        '7732-18-5':'water','64-17-5':'ethanol','67-56-1':'methanol','67-64-1':'acetone',
        '67-63-0':'2-propanol','141-78-6':'ethyl acetate','108-88-3':'toluene',
        '71-43-2':'benzene','110-54-3':'n-hexane','110-82-7':'cyclohexane','109-99-9':'THF',
        '67-66-3':'chloroform','56-23-5':'CCl4','142-82-5':'n-heptane','111-65-9':'n-octane',
        '71-36-3':'1-butanol','111-87-5':'1-octanol','110-86-1':'pyridine',
        '75-05-8':'acetonitrile','78-93-3':'2-butanone','108-94-1':'cyclohexanone',
        '60-29-7':'diethyl ether','108-39-4':'m-cresol','95-48-7':'o-cresol',
        '106-44-5':'p-cresol','86-73-7':'fluorene','98-95-3':'nitrobenzene',
        '107-06-2':'1,2-dichloroethane','71-55-6':'1,1,1-trichloroethane',
    }

    # ----- 1. SLE data + per-solute top solvents -----
    print("\n[1/8] Loading SLE data + selecting solvents ...")
    sle = pd.read_parquet(OUT / 'sle_fair_filtered.parquet')
    print(f"  Fair-comparison SLE records: {len(sle):,}")

    SOLUTE_SOLVENTS = {}
    for cas_sol, name_sol, family in SOLUTES:
        sub = sle[sle['CAS_solute'] == cas_sol]
        if not len(sub):
            print(f"  {name_sol}: no data"); continue
        sc = (sub.groupby('CAS_solvent')
              .agg(n=('T_K','count'), T_min=('T_K','min'), T_max=('T_K','max'),
                   x1_min=('X1','min'), x1_max=('X1','max'))
              .reset_index().sort_values('n', ascending=False))
        # Prefer wide-T-span solvents; fall back to top by n
        wide = sc[sc['T_max'] - sc['T_min'] >= 5]
        chosen = (wide if len(wide) >= 4 else sc).head(4)
        SOLUTE_SOLVENTS[cas_sol] = []
        print(f"\n  {name_sol} ({cas_sol}):")
        for _, r in chosen.iterrows():
            SOLUTE_SOLVENTS[cas_sol].append({
                'cas': r['CAS_solvent'],
                'name': SOLVENT_NAMES.get(r['CAS_solvent'], f"CAS-{r['CAS_solvent']}"),
                'n': int(r['n']), 'T_min': float(r['T_min']), 'T_max': float(r['T_max']),
                'x1_min': float(r['x1_min']), 'x1_max': float(r['x1_max']),
            })
            print(f"    {SOLVENT_NAMES.get(r['CAS_solvent'], r['CAS_solvent']):<18} "
                  f"n={int(r['n']):>4}  T={r['T_min']:.0f}-{r['T_max']:.0f}K  "
                  f"x={r['x1_min']:.4f}-{r['x1_max']:.4f}")

    # ----- 2. Load σ-profiles -----
    print("\n[2/8] Loading σ-profiles ...")
    master = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    master_ok = master[master.sigma_status == 'ok']
    cas2cid = dict(zip(master_ok['cas_rn'].astype(str), master_ok['cid'].astype(int)))

    bell_db  = cCOSMO.DelawareProfileDatabase(str(BELL_COMPLIST), str(BELL_SIGMA_DIR))
    pyscf_db = cCOSMO.DirectImport()

    needed_cas = set()
    for cas_sol, _, _ in SOLUTES:
        needed_cas.add(cas_sol)
    for solvents in SOLUTE_SOLVENTS.values():
        for s in solvents:
            needed_cas.add(s['cas'])

    loaded = {}
    for cas in needed_cas:
        info = {'bell': False, 'pyscf': False, 'bell_name': None, 'cid': None}
        cid = cas2cid.get(cas)
        if cid is not None:
            try:
                pyscf_db.add_profile(str(cid), str(PYSCF_SIGMA_DIR))
                info['pyscf'] = True; info['cid'] = cid
            except Exception as e:
                print(f"  PySCF add fail {cas}: {e}")
        try:
            bell_name = bell_db.normalize_identifier(cas)
            bell_db.add_profile(bell_name)
            info['bell'] = True; info['bell_name'] = bell_name
        except Exception as e:
            print(f"  Bell add fail {cas}: {e}")
        loaded[cas] = info

    n_both = sum(1 for v in loaded.values() if v['bell'] and v['pyscf'])
    print(f"  Loaded both DBs: {n_both}/{len(needed_cas)}")
    missing = [c for c, v in loaded.items() if not (v['bell'] and v['pyscf'])]
    if missing:
        print(f"  Missing in at least one DB: {missing}")

    # ----- 3. Solubility solver -----
    print("\n[3/8] Defining iterative solubility solver ...")
    R = 8.314e-3  # kJ/mol/K

    def apply_params(cosmo, p):
        c = cosmo.get_mutable_COSMO_constants()
        c.A_ES, c.B_ES = p['A_ES'], p['B_ES']
        c.c_OH_OH, c.c_OH_OT, c.c_OT_OT = p['c_OH_OH'], p['c_OH_OT'], p['c_OT_OT']

    def solve_solubility(cosmo, params, T, Tm, Hfus, max_iter=80, tol=1e-6):
        """ln x_sat = -ΔHfus/R (1/T - 1/Tm) - ln γ_sat. Damped Picard iteration."""
        apply_params(cosmo, params)
        ln_x_ideal = -Hfus / R * (1.0/T - 1.0/Tm)
        x = min(max(np.exp(ln_x_ideal), 1e-8), 0.999)
        for _ in range(max_iter):
            z = np.array([x, 1.0 - x])
            try:
                lng = cosmo.get_lngamma(T, z)
            except Exception:
                return None
            ln_x_new = ln_x_ideal - float(lng[0])
            x_new = min(max(np.exp(ln_x_new), 1e-12), 0.9999)
            if abs(x_new - x) < tol * max(x, 1e-8):
                return x_new
            x = 0.5 * x_new + 0.5 * x  # damping
        return x

    # ----- 4. Compute curves -----
    print("\n[4/8] Computing solubility curves ...")
    t0_all = time.time()
    curves = []
    for cas_sol, name_sol, family in SOLUTES:
        if cas_sol not in SOLUTE_SOLVENTS: continue
        sli = loaded[cas_sol]
        if not (sli['bell'] and sli['pyscf']):
            print(f"  Skip {name_sol}: σ-profile missing"); continue
        if cas_sol not in mp_lookup:
            print(f"  Skip {name_sol}: Tm/Hfus missing"); continue
        Tm = mp_lookup[cas_sol]['Tm_K']
        Hfus = mp_lookup[cas_sol]['Hfus_kJ_mol']
        print(f"\n  {name_sol}  Tm={Tm:.1f}K  ΔHfus={Hfus:.2f} kJ/mol")
        for sinfo in SOLUTE_SOLVENTS[cas_sol]:
            cas_solv = sinfo['cas']; name_solv = sinfo['name']
            sv = loaded[cas_solv]
            if not (sv['bell'] and sv['pyscf']):
                print(f"    Skip {name_solv}: σ-profile missing"); continue
            T_min = max(sinfo['T_min'] - 5.0, 200.0)
            T_max = min(sinfo['T_max'] + 5.0, Tm - 0.5, 500.0)
            if T_max <= T_min:
                T_max = min(sinfo['T_max'], Tm - 0.5)
            T_grid = np.linspace(T_min, T_max, 25)
            try:
                cosmo_bell  = cCOSMO.COSMO3([sli['bell_name'], sv['bell_name']], bell_db)
                cosmo_pyscf = cCOSMO.COSMO3([str(sli['cid']),  str(sv['cid'])],  pyscf_db)
            except Exception as e:
                print(f"    Skip {name_solv}: COSMO3 build failed: {e}"); continue
            setups = [
                ('A', cosmo_bell,  PARAMS_DEFAULT),
                ('B', cosmo_pyscf, PARAMS_REFIT),
                ('C', cosmo_pyscf, PARAMS_DEFAULT),
                ('D', cosmo_bell,  PARAMS_REFIT),
            ]
            t0 = time.time()
            n_pts = 0
            for setup, cosmo, params in setups:
                for T in T_grid:
                    x_sat = solve_solubility(cosmo, params, T, Tm, Hfus)
                    if x_sat is not None:
                        curves.append({
                            'solute': name_sol, 'solute_cas': cas_sol,
                            'solvent': name_solv, 'solvent_cas': cas_solv,
                            'family': family, 'setup': setup, 'T_K': float(T),
                            'x_sat': float(x_sat), 'Tm_K': Tm, 'Hfus_kJ_mol': Hfus})
                        n_pts += 1
            print(f"    {name_solv:<18} {n_pts:>3} pts  ({time.time()-t0:.1f}s)")

    curves_df = pd.DataFrame(curves)
    curves_df.to_parquet(OUT / 'sle_curves_4way.parquet', index=False)
    print(f"\n  Total curve points: {len(curves_df):,}")
    print(f"  Wall: {(time.time()-t0_all)/60:.1f} min")

    # ----- 5. Experimental -----
    print("\n[5/8] Extracting experimental data ...")
    exp_rows = []
    for cas_sol, name_sol, _ in SOLUTES:
        if cas_sol not in SOLUTE_SOLVENTS: continue
        for sinfo in SOLUTE_SOLVENTS[cas_sol]:
            sub = sle[(sle['CAS_solute'] == cas_sol) & (sle['CAS_solvent'] == sinfo['cas'])]
            for _, r in sub.iterrows():
                exp_rows.append({'solute': name_sol, 'solvent': sinfo['name'],
                                 'T_K': float(r['T_K']), 'x_sat': float(r['X1'])})
    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_parquet(OUT / 'sle_experimental.parquet', index=False)
    print(f"  Experimental points: {len(exp_df):,}")

    # ----- 6. Main figure (2×3, A vs B) -----
    print("\n[6/8] Main paper figure (2×3) ...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for i, (cas_sol, name_sol, family) in enumerate(SOLUTES):
        if cas_sol not in SOLUTE_SOLVENTS: continue
        ax = axes.flat[i]
        sinfo = SOLUTE_SOLVENTS[cas_sol][0]
        name_solv = sinfo['name']
        for setup, color, ls, lab in [
            ('A', 'gray',    '--', 'Bell + Hsieh'),
            ('B', '#d62728', '-',  'Our + Refit ★'),
        ]:
            c = curves_df[(curves_df.solute==name_sol)&(curves_df.solvent==name_solv)&
                          (curves_df.setup==setup)].sort_values('T_K')
            if len(c):
                ax.plot(c['x_sat'], c['T_K'], color=color, linestyle=ls, lw=2, label=lab)
        e = exp_df[(exp_df.solute==name_sol) & (exp_df.solvent==name_solv)]
        if len(e):
            ax.scatter(e['x_sat'], e['T_K'], c='black', s=30, zorder=5, label=f'NIST exp (n={len(e)})')
        ax.set_xlabel(f'x_sat ({name_sol})', fontsize=10)
        ax.set_ylabel('T [K]', fontsize=10)
        ax.set_title(f'{name_sol} in {name_solv}  ({family})', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=9)
    fig.suptitle('SLE Solubility — Open-source PySCF+Refit (B) vs Commercial Bell+Hsieh (A)',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(FIG / 'sle_main_paper.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'sle_main_paper.png'}")

    # ----- 7. SI 6×4 figure (all 4 setups) -----
    print("\n[7/8] SI 6×4 figure (all 4 setups) ...")
    fig, axes = plt.subplots(6, 4, figsize=(20, 25))
    for i, (cas_sol, name_sol, family) in enumerate(SOLUTES):
        if cas_sol not in SOLUTE_SOLVENTS: continue
        for j in range(4):
            ax = axes[i, j]
            if j >= len(SOLUTE_SOLVENTS[cas_sol]):
                ax.axis('off'); continue
            sinfo = SOLUTE_SOLVENTS[cas_sol][j]
            name_solv = sinfo['name']
            for setup, color, ls, lab in [
                ('A', 'gray',    '--', 'A: Bell+Hsieh'),
                ('B', '#d62728', '-',  'B: Our+Refit ★'),
                ('C', '#1f77b4', ':',  'C: Our+Hsieh'),
                ('D', '#ff7f0e', '-.', 'D: Bell+Refit'),
            ]:
                c = curves_df[(curves_df.solute==name_sol)&(curves_df.solvent==name_solv)&
                              (curves_df.setup==setup)].sort_values('T_K')
                if len(c):
                    ax.plot(c['x_sat'], c['T_K'], color=color, linestyle=ls, lw=1.5, label=lab)
            e = exp_df[(exp_df.solute==name_sol) & (exp_df.solvent==name_solv)]
            if len(e):
                ax.scatter(e['x_sat'], e['T_K'], c='black', s=15, zorder=5)
            ax.set_xlabel('x_sat', fontsize=8)
            ax.set_ylabel('T [K]', fontsize=8)
            ax.set_title(f'{name_sol} in {name_solv}', fontsize=9, fontweight='bold')
            ax.tick_params(labelsize=7); ax.grid(True, alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(loc='best', fontsize=7)
    fig.suptitle('SLE 4-way comparison — 6 solutes × 4 solvents (T-x diagrams)',
                 fontsize=13, fontweight='bold', y=1.001)
    plt.tight_layout()
    plt.savefig(FIG / 'sle_SI_full.png', dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'sle_SI_full.png'}")

    # ----- 8. Metrics (RMSE log10(x_sat), AAD%) -----
    print("\n[8/8] Aggregate metrics ...")
    metrics = []
    for cas_sol, name_sol, family in SOLUTES:
        if cas_sol not in SOLUTE_SOLVENTS: continue
        for sinfo in SOLUTE_SOLVENTS[cas_sol]:
            name_solv = sinfo['name']
            e = exp_df[(exp_df.solute==name_sol) & (exp_df.solvent==name_solv)]
            if not len(e): continue
            for setup in 'ABCD':
                c = curves_df[(curves_df.solute==name_sol) & (curves_df.solvent==name_solv) &
                              (curves_df.setup==setup)].sort_values('T_K')
                if len(c) < 2: continue
                x_pred = np.interp(e['T_K'].values, c['T_K'].values, c['x_sat'].values)
                valid = (e['x_sat'].values > 0) & (x_pred > 0)
                if valid.sum() < 2: continue
                lp = np.log10(x_pred[valid])
                le = np.log10(e['x_sat'].values[valid])
                rmse = float(np.sqrt(np.mean((lp - le) ** 2)))
                aad  = float(np.mean(np.abs(x_pred[valid] - e['x_sat'].values[valid])
                                      / e['x_sat'].values[valid]) * 100)
                metrics.append({'solute': name_sol, 'solvent': name_solv, 'family': family,
                                'setup': setup, 'n_exp': int(valid.sum()),
                                'rmse_log10': rmse, 'aad_pct': aad})
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT / 'sle_metrics.csv', index=False)

    print("\n" + "=" * 70)
    print("SLE 4-way comparison  (interpolate predicted x_sat onto experimental T)")
    print("=" * 70)
    for setup, lab in [('A','A: Bell + Hsieh'), ('B','B: Our + Refit ★'),
                        ('C','C: Our + Hsieh'),  ('D','D: Bell + Refit')]:
        sub = metrics_df[metrics_df.setup == setup]
        if not len(sub): continue
        print(f"\n  {lab}")
        print(f"    mean RMSE log10(x_sat): {sub.rmse_log10.mean():.3f}")
        print(f"    mean AAD%:              {sub.aad_pct.mean():.1f}%")
        print(f"    median RMSE log10:      {sub.rmse_log10.median():.3f}")
        print(f"    median AAD%:            {sub.aad_pct.median():.1f}%")

    print("\n" + "=" * 70)
    print(f"PER-SOLUTE  mean RMSE log10(x_sat)")
    print("=" * 70)
    print(f"\n  {'Solute':<14} {'Family':<8}    {'A':>7}  {'B':>7}  {'C':>7}  {'D':>7}  {'B/A':>7}")
    print("  " + "-" * 70)
    per_solute_summary = []
    for cas_sol, name_sol, family in SOLUTES:
        sub = metrics_df[metrics_df.solute == name_sol]
        if not len(sub): continue
        rA = sub[sub.setup=='A'].rmse_log10.mean()
        rB = sub[sub.setup=='B'].rmse_log10.mean()
        rC = sub[sub.setup=='C'].rmse_log10.mean()
        rD = sub[sub.setup=='D'].rmse_log10.mean()
        if pd.notna(rA) and pd.notna(rB) and rA > 0:
            ratio = rB / rA
            marker = '✅' if ratio < 1.0 else ('≈' if ratio < 1.1 else '⚠️')
            print(f"  {name_sol:<14} {family:<8}    {rA:>7.3f}  {rB:>7.3f}  {rC:>7.3f}  {rD:>7.3f}  {ratio:>6.2f}× {marker}")
            per_solute_summary.append({'solute': name_sol, 'family': family,
                                       'A': rA, 'B': rB, 'C': rC, 'D': rD, 'B_over_A': ratio})

    results = {
        'method': 'SLE 4-way fair comparison',
        'solutes': [{'cas': c, 'name': n, 'family': f} for c, n, f in SOLUTES],
        'overall_metrics': {
            s: {'mean_rmse_log10': float(metrics_df[metrics_df.setup==s].rmse_log10.mean()),
                'mean_aad_pct':   float(metrics_df[metrics_df.setup==s].aad_pct.mean()),
                'median_rmse_log10': float(metrics_df[metrics_df.setup==s].rmse_log10.median()),
                'median_aad_pct':    float(metrics_df[metrics_df.setup==s].aad_pct.median())}
            for s in 'ABCD'},
        'per_solute': per_solute_summary,
    }
    with open(OUT / 'sle_summary.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("✅ Phase C-5 Step 5b COMPLETE")
    print("=" * 70)
    print(f"\nSaved:")
    print(f"  figures/sle/sle_main_paper.png  ⭐ Paper main")
    print(f"  figures/sle/sle_SI_full.png      SI 4-way")
    print(f"  refit_data/sle_evaluation/sle_curves_4way.parquet")
    print(f"  refit_data/sle_evaluation/sle_experimental.parquet")
    print(f"  refit_data/sle_evaluation/sle_metrics.csv")
    print(f"  refit_data/sle_evaluation/sle_summary.json")
