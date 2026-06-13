#!/usr/bin/env python
"""Section 4.4 — VLE 4-way validation: 12 binary systems."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/build')
import cCOSMO
import numpy as np
import pandas as pd

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
PYSCF_SIGMA_DIR  = ROOT / 'sigma_profiles/main'
BELL_COMPLIST    = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/complist.txt')
BELL_SIGMA_DIR   = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/sigma3/')
SEC = ROOT / 'paper_materials/section_4_4'
TABLE_DIR = SEC / 'section_4_4_tables'
EXP_DIR = SEC / 'experimental_data'
FIG = ROOT / 'figures/section_4_4'


if __name__ == "__main__":
    for p in [SEC, TABLE_DIR, EXP_DIR, FIG]: p.mkdir(parents=True, exist_ok=True)

    # ---------- Antoine constants ----------
    # log10(P/mmHg) = A − B/(T_C + C), T_C in Celsius. Multiply by 0.133322 → kPa.
    # Source: NIST WebBook & Yaws (1989), valid in range below.
    ANTOINE = {
        '7732-18-5': dict(A=8.07131,  B=1730.63,  C=233.426, name='water',         T_range=(1, 100)),
        '67-56-1':   dict(A=8.07240,  B=1574.99,  C=238.870, name='methanol',      T_range=(15, 84)),
        '64-17-5':   dict(A=8.20417,  B=1642.89,  C=230.300, name='ethanol',       T_range=(0, 79)),
        '67-63-0':   dict(A=8.11700,  B=1580.92,  C=219.610, name='2-propanol',    T_range=(0, 82)),
        '67-64-1':   dict(A=7.11714,  B=1210.595, C=229.664, name='acetone',       T_range=(-13, 55)),
        '71-43-2':   dict(A=6.90565,  B=1211.033, C=220.790, name='benzene',       T_range=(8, 103)),
        '108-88-3':  dict(A=6.95464,  B=1344.800, C=219.482, name='toluene',       T_range=(6, 137)),
        '110-82-7':  dict(A=6.84130,  B=1201.531, C=222.647, name='cyclohexane',   T_range=(20, 81)),
        '110-54-3':  dict(A=6.87601,  B=1171.170, C=224.410, name='n-hexane',      T_range=(-25, 92)),
        '142-82-5':  dict(A=6.89386,  B=1264.370, C=216.640, name='n-heptane',     T_range=(2, 124)),
        # ---- New compounds for Section 4.4 ----
        '64-19-7':   dict(A=7.38782,  B=1533.313, C=222.309, name='acetic acid',   T_range=(17, 118)),
        '141-78-6':  dict(A=7.10179,  B=1244.951, C=217.881, name='ethyl acetate', T_range=(16, 127)),
        '67-66-3':   dict(A=6.95465,  B=1170.966, C=226.232, name='chloroform',    T_range=(-10, 60)),
        '75-05-8':   dict(A=7.07735,  B=1279.200, C=224.000, name='acetonitrile',  T_range=(  4, 117)),
    }

    def p_sat_kPa(cas, T_K):
        a = ANTOINE[cas]
        T_C = T_K - 273.15
        return 10 ** (a['A'] - a['B'] / (T_C + a['C'])) * 0.133322

    # ---------- Refit params ----------
    J = json.load(open(ROOT / 'refit_data/refit_results/sequential_final_params.json'))
    PARAMS_REFIT  = {'AES': J['final_params']['A_ES'],  'BES': J['final_params']['B_ES'],
                     'c_OH_OH': J['final_params']['c_OH_OH'], 'c_OH_OT': J['final_params']['c_OH_OT'],
                     'c_OT_OT': J['final_params']['c_OT_OT']}
    PARAMS_DEFAULT = {'AES': J['hsieh_defaults']['A_ES'], 'BES': J['hsieh_defaults']['B_ES'],
                      'c_OH_OH': J['hsieh_defaults']['c_OH_OH'],
                      'c_OH_OT': J['hsieh_defaults']['c_OH_OT'],
                      'c_OT_OT': J['hsieh_defaults']['c_OT_OT']}

    # ---------- 12 systems ----------
    # (cas1, cas2, T_K_target, source_prefix, set_id, category, name)
    SYSTEMS = [
        # 1-2: NHB–NHB
        ('71-43-2',  '110-82-7', 333.15, 'TDE', 14095, 'NHB-NHB',         'benzene + cyclohexane'),
        ('142-82-5', '108-88-3', 298.15, 'TDE', 33416, 'NHB-NHB',         'n-heptane + toluene'),
        # 3-5: Type II polar-NHB / HB(OH)-NHB
        ('64-17-5',  '110-82-7', 303.15, 'TDE',  3123, 'Type-II-polar-NHB','ethanol + cyclohexane'),
        ('67-64-1',  '110-54-3', 293.15, 'TDE',  9034, 'Type-II-polar-NHB','acetone + n-hexane'),
        ('141-78-6', '110-82-7', 313.15, 'TDE', 36843, 'Type-II-polar-NHB','ethyl acetate + cyclohexane'),  # NEW
        # 6-8: HB(OH)–water (Type III alcoholic-aqueous)
        ('64-17-5',  '7732-18-5',323.15, 'TDE',  4226, 'HB(OH)-water',    'ethanol + water'),
        ('67-56-1',  '7732-18-5',322.90, 'TDE',  7342, 'HB(OH)-water',    'methanol + water'),
        ('67-63-0',  '7732-18-5',353.15, 'TDE',  8398, 'HB(OH)-water',    '2-propanol + water'),
        # 9-10: Polar/acid–aqueous
        ('67-64-1',  '7732-18-5',308.15, 'TDE',  9447, 'polar/acid-water','acetone + water'),
        ('7732-18-5','64-19-7', 353.00, 'TDE',  5128, 'polar/acid-water','water + acetic acid'),       # NEW
        # 11-12: Non-aqueous polar-polar / HB(OH)-OT
        ('67-66-3',  '67-64-1', 323.20, 'TDE',  8514, 'non-aq-polar-polar','chloroform + acetone'),    # NEW
        ('67-56-1',  '75-05-8', 298.15, 'TDE',  5658, 'non-aq-polar-polar','methanol + acetonitrile'), # NEW
    ]
    CATEGORIES = ['NHB-NHB', 'Type-II-polar-NHB', 'HB(OH)-water',
                  'polar/acid-water', 'non-aq-polar-polar']

    print("=" * 70)
    print(f"Section 4.4 — VLE 4-way validation on {len(SYSTEMS)} systems")
    print("=" * 70)

    # ---------- Load DBs ----------
    print("\n[1/7] Loading σ-profile databases ...")
    m = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    m_ok = m[m.sigma_status == 'ok']
    cas2cid = dict(zip(m_ok.cas_rn.astype(str), m_ok.cid.astype(int)))

    bell_db  = cCOSMO.DelawareProfileDatabase(str(BELL_COMPLIST), str(BELL_SIGMA_DIR))
    pyscf_db = cCOSMO.DirectImport()

    needed = sorted({c for s in SYSTEMS for c in (s[0], s[1])})
    bell_names = {}
    for cas in needed:
        cid = cas2cid[cas]
        pyscf_db.add_profile(str(cid), str(PYSCF_SIGMA_DIR))
        bn = bell_db.normalize_identifier(cas)
        bell_db.add_profile(bn)
        bell_names[cas] = bn
    print(f"  Loaded both DBs for {len(needed)} unique compounds")

    # ---------- Load experimental ----------
    print("\n[2/7] Extracting experimental P-x-y from NIST VLE ...")
    vle = pd.read_parquet(ROOT / 'refit_data/vle_evaluation/vle_fair_filtered.parquet')

    def get_exp(cas1, cas2, src_pfx, set_id):
        cas_match = (((vle.CAS1_fmt == cas1) & (vle.CAS2_fmt == cas2)) |
                     ((vle.CAS1_fmt == cas2) & (vle.CAS2_fmt == cas1)))
        sub = vle[(vle.set_id == set_id) & vle.source.str.startswith(src_pfx) & cas_match].copy()
        # orient so component 1 == cas1
        swap = (sub.CAS1_fmt == cas2)
        if swap.any():
            sub.loc[swap, ['X1', 'Y1']] = 1.0 - sub.loc[swap, ['X1', 'Y1']].values
        return sub.sort_values('X1').reset_index(drop=True)

    # ---------- COSMO helpers ----------
    def apply_params(cosmo, p):
        c = cosmo.get_mutable_COSMO_constants()
        c.A_ES, c.B_ES = p['AES'], p['BES']
        c.c_OH_OH, c.c_OH_OT, c.c_OT_OT = p['c_OH_OH'], p['c_OH_OT'], p['c_OT_OT']

    def predict_Pxy(cas1, cas2, T_K, db, params, x1_arr):
        if isinstance(db, cCOSMO.DirectImport):
            names = [str(cas2cid[cas1]), str(cas2cid[cas2])]
        else:
            names = [bell_names[cas1], bell_names[cas2]]
        cosmo = cCOSMO.COSMO3(names, db)
        apply_params(cosmo, params)
        Ps1 = p_sat_kPa(cas1, T_K)
        Ps2 = p_sat_kPa(cas2, T_K)
        P = np.zeros(len(x1_arr))
        y1 = np.zeros(len(x1_arr))
        for i, x1 in enumerate(x1_arr):
            z = np.array([x1, 1.0 - x1])
            lg = cosmo.get_lngamma(T_K, z)
            g1, g2 = float(np.exp(lg[0])), float(np.exp(lg[1]))
            Pt = x1 * g1 * Ps1 + (1.0 - x1) * g2 * Ps2
            P[i] = Pt
            y1[i] = x1 * g1 * Ps1 / Pt if Pt > 0 else np.nan
        return P, y1

    # ---------- Loop over systems ----------
    print("\n[3/7] Per-system 4-way bubble-point predictions ...")
    system_results = []
    x_grid = np.linspace(0.001, 0.999, 51)
    setups_meta = [
        ('A', bell_db,  PARAMS_DEFAULT, 'Bell DMol3 σ + Hsieh-2010 default'),
        ('B', pyscf_db, PARAMS_REFIT,   'PySCF σ + sequential refit ★'),
        ('C', pyscf_db, PARAMS_DEFAULT, 'PySCF σ + Hsieh-2010 default'),
        ('D', bell_db,  PARAMS_REFIT,   'Bell DMol3 σ + sequential refit'),
    ]

    for cas1, cas2, T_K, src, sid, cat, label in SYSTEMS:
        e = get_exp(cas1, cas2, src, sid)
        if len(e) == 0:
            print(f"  ⚠️  No experimental records for {label}")
            continue
        x_exp = e['X1'].to_numpy()
        y_exp = e['Y1'].to_numpy()
        P_exp = e['P_kPa'].to_numpy()
        T_ref = float(e['T_K'].mean())

        sys_rec = {'cas1': cas1, 'cas2': cas2, 'label': label, 'category': cat,
                   'T_K': T_ref, 'set_id': sid, 'source': src, 'n_exp': int(len(e)),
                   'Ps1_kPa': p_sat_kPa(cas1, T_ref), 'Ps2_kPa': p_sat_kPa(cas2, T_ref),
                   'exp': {'x1': x_exp.tolist(), 'y1': y_exp.tolist(), 'P_kPa': P_exp.tolist()},
                   'setups': {}, 'curves': {}}

        # Curves for plotting
        for setup, db, params, _desc in setups_meta:
            P_c, y_c = predict_Pxy(cas1, cas2, T_ref, db, params, x_grid)
            sys_rec['curves'][setup] = {'x1': x_grid.tolist(), 'P': P_c.tolist(), 'y1': y_c.tolist()}
            # At experimental x1
            P_pred, y_pred = predict_Pxy(cas1, cas2, T_ref, db, params, x_exp)
            valid = (P_exp > 0) & np.isfinite(P_pred) & np.isfinite(y_pred)
            if valid.sum():
                aard_p = float(np.mean(np.abs(P_pred[valid] - P_exp[valid]) / P_exp[valid]) * 100)
                aad_y = float(np.mean(np.abs(y_pred[valid] - y_exp[valid])) * 100)
            else:
                aard_p = aad_y = float('nan')
            sys_rec['setups'][setup] = {'AARD_P_pct': aard_p, 'AAD_y1_x100': aad_y,
                                         'P_pred_at_exp': P_pred.tolist(),
                                         'y_pred_at_exp': y_pred.tolist()}
        system_results.append(sys_rec)
        aards = "  ".join([f"{s}={sys_rec['setups'][s]['AARD_P_pct']:5.1f}%" for s in 'ABCD'])
        print(f"  {label:<32s} T={T_ref:5.1f}K n={sys_rec['n_exp']:2d}  {aards}")

        # Save experimental CSV
        short = label.replace(' + ', '_').replace(' ', '').replace(',', '')
        e[['X1', 'Y1', 'P_kPa', 'T_K']].to_csv(EXP_DIR / f'{short}_isoT.csv', index=False)

    # ---------- Aggregate ----------
    print("\n[4/7] Aggregating by category + overall ...")
    # Per-setup overall + per-category
    cat_records = {c: {'systems': [], 'AARD_P': {}, 'AAD_y1': {}} for c in CATEGORIES}
    for sr in system_results:
        cat_records[sr['category']]['systems'].append(sr['label'])

    cat_summary = {}
    for cat in CATEGORIES:
        rows = [sr for sr in system_results if sr['category'] == cat]
        cat_summary[cat] = {
            'n_systems': len(rows),
            'n_records': int(sum(r['n_exp'] for r in rows)),
            'systems': [r['label'] for r in rows],
            'AARD_P': {s: float(np.mean([r['setups'][s]['AARD_P_pct'] for r in rows])) for s in 'ABCD'},
            'AAD_y1': {s: float(np.mean([r['setups'][s]['AAD_y1_x100'] for r in rows])) for s in 'ABCD'},
        }

    overall = {
        'n_systems': len(system_results),
        'n_records_total': int(sum(r['n_exp'] for r in system_results)),
        'AARD_P_mean': {s: float(np.mean([r['setups'][s]['AARD_P_pct'] for r in system_results])) for s in 'ABCD'},
        'AAD_y1_mean': {s: float(np.mean([r['setups'][s]['AAD_y1_x100'] for r in system_results])) for s in 'ABCD'},
    }
    overall['B_over_A_AARD_P'] = overall['AARD_P_mean']['B'] / overall['AARD_P_mean']['A']

    print(f"\n  Overall AARD-P (mean over {overall['n_systems']} systems):")
    for s in 'ABCD':
        print(f"    {s}: AARD-P={overall['AARD_P_mean'][s]:.2f}%  AAD-y1={overall['AAD_y1_mean'][s]:.2f}")
    print(f"    B/A = {overall['B_over_A_AARD_P']:.3f}")

    print("\n  Categorical mean AARD-P:")
    for cat in CATEGORIES:
        cs = cat_summary[cat]
        if cs['n_systems'] == 0: continue
        aa = cs['AARD_P']
        print(f"    {cat:<22} (n={cs['n_systems']}): A={aa['A']:5.2f}  B={aa['B']:5.2f}  "
              f"C={aa['C']:5.2f}  D={aa['D']:5.2f}  B/A={aa['B']/aa['A']:.2f}×")

    # ---------- Per-system CSV ----------
    per_sys_rows = []
    for sr in system_results:
        per_sys_rows.append({
            'system': sr['label'],
            'category': sr['category'],
            'T_K': round(sr['T_K'], 2),
            'set_id': sr['set_id'],
            'source': sr['source'],
            'n_exp': sr['n_exp'],
            'AARD_P_A': round(sr['setups']['A']['AARD_P_pct'], 3),
            'AARD_P_B': round(sr['setups']['B']['AARD_P_pct'], 3),
            'AARD_P_C': round(sr['setups']['C']['AARD_P_pct'], 3),
            'AARD_P_D': round(sr['setups']['D']['AARD_P_pct'], 3),
            'AAD_y1_A': round(sr['setups']['A']['AAD_y1_x100'], 3),
            'AAD_y1_B': round(sr['setups']['B']['AAD_y1_x100'], 3),
            'AAD_y1_C': round(sr['setups']['C']['AAD_y1_x100'], 3),
            'AAD_y1_D': round(sr['setups']['D']['AAD_y1_x100'], 3),
        })
    per_sys_df = pd.DataFrame(per_sys_rows)
    per_sys_df.to_csv(SEC / 'vle_per_system_results.csv', index=False)
    print(f"\n  Saved per-system: {SEC / 'vle_per_system_results.csv'}")

    # ---------- Antoine CSV ----------
    antoine_rows = [{'CAS': c, 'name': a['name'], 'A': a['A'], 'B': a['B'], 'C': a['C'],
                     'T_range_C': f"{a['T_range'][0]}-{a['T_range'][1]}",
                     'form': 'log10(P/mmHg) = A − B/(T_C + C)'}
                     for c, a in ANTOINE.items()]
    pd.DataFrame(antoine_rows).to_csv(SEC / 'antoine_constants.csv', index=False)
    print(f"  Saved Antoine: {SEC / 'antoine_constants.csv'}")

    # ---------- JSON ----------
    stats = {
        'n_systems': len(SYSTEMS),
        'systems': [{
            'name': sr['label'], 'category': sr['category'],
            'T_K': sr['T_K'], 'set_id': sr['set_id'], 'source': sr['source'],
            'n_exp': sr['n_exp'],
            'Ps1_kPa': sr['Ps1_kPa'], 'Ps2_kPa': sr['Ps2_kPa'],
            'A': sr['setups']['A'], 'B': sr['setups']['B'],
            'C': sr['setups']['C'], 'D': sr['setups']['D'],
        } for sr in system_results],
        'categorical': cat_summary,
        'overall': overall,
        'antoine_constants': {c: {'A': a['A'], 'B': a['B'], 'C': a['C'],
                                  'T_range_C': list(a['T_range']), 'name': a['name']}
                              for c, a in ANTOINE.items()},
        'methodology': {
            'p_sat_form': 'log10(P/mmHg) = A − B/(T_C + C), Antoine; multiply by 0.133322 to convert to kPa',
            'p_sat_source': 'NIST WebBook & Yaws (1989)',
            'modified_raoult': 'P_total = x1·γ1·P°1 + x2·γ2·P°2',
            'metric_P': 'AARD-P = (100/n) Σ |P_calc − P_exp| / P_exp',
            'metric_y': 'AAD-y1 = (100/n) Σ |y1_calc − y1_exp|',
        },
    }
    with open(SEC / 'section_4_4_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved JSON: {SEC / 'section_4_4_stats.json'}")

    # Also save curve data for figure regeneration
    curves_payload = {'systems': []}
    for sr in system_results:
        curves_payload['systems'].append({
            'name': sr['label'], 'category': sr['category'], 'T_K': sr['T_K'],
            'exp': sr['exp'], 'curves': sr['curves'],
            'AARD_P': {s: sr['setups'][s]['AARD_P_pct'] for s in 'ABCD'},
            'AAD_y1': {s: sr['setups'][s]['AAD_y1_x100'] for s in 'ABCD'},
        })
    with open(SEC / 'vle_curves_4way.json', 'w') as f:
        json.dump(curves_payload, f, indent=2)

    # ---------- Figures ----------
    print("\n[5/7] Figures ...")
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
    LW  = {'A': 1.5,  'B': 2.2, 'C': 1.5, 'D': 1.5}
    LBL = {'A': 'Setup A: Bell + Hsieh',
           'B': 'Setup B: Our + Refit ★',
           'C': 'Setup C: Our + Hsieh',
           'D': 'Setup D: Bell + Refit'}

    def plot_pxy(ax, sr, setups_to_show, show_legend=True):
        e = sr['exp']
        for setup in setups_to_show:
            c = sr['curves'][setup]
            ax.plot(c['x1'], c['P'], color=COL[setup], ls=LS[setup], lw=LW[setup],
                    label=f"{setup}: AARD-P = {sr['setups'][setup]['AARD_P_pct']:.1f}%"
                           if show_legend else None)
            ax.plot(c['y1'], c['P'], color=COL[setup], ls=LS[setup], lw=LW[setup], alpha=0.55)
        # Experimental
        ax.scatter(e['x1'], e['P_kPa'], c='black', s=28, marker='o',
                   edgecolor='white', linewidth=0.5, zorder=5,
                   label=f"exp x₁ (n={sr['n_exp']})" if show_legend else None)
        ax.scatter(e['y1'], e['P_kPa'], facecolors='none', edgecolors='black', s=28,
                   marker='s', linewidth=1.0, zorder=5,
                   label='exp y₁' if show_legend else None)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f'$x_1$, $y_1$  ({sr["label"].split(" + ")[0]})')
        ax.set_ylabel('P [kPa]')
        ax.set_title(f'{sr["label"]}  @ {sr["T_K"]:.1f} K  ({sr["category"]})',
                     fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Setup info → wrap setups attribute name for plotting (we use sr['setups'] which has AARD_P_pct)
    # So redefine:
    def plot_pxy(ax, sr, setups_to_show, show_legend=True):
        e = sr['exp']
        for setup in setups_to_show:
            c = sr['curves'][setup]
            aard = sr['setups'][setup]['AARD_P_pct']
            ax.plot(c['x1'], c['P'], color=COL[setup], ls=LS[setup], lw=LW[setup],
                    label=f"{setup}: AARD-P={aard:.1f}%" if show_legend else None)
            ax.plot(c['y1'], c['P'], color=COL[setup], ls=LS[setup], lw=LW[setup], alpha=0.5)
        ax.scatter(e['x1'], e['P_kPa'], c='black', s=28, marker='o',
                   edgecolor='white', linewidth=0.5, zorder=5,
                   label=f"exp x₁ (n={sr['n_exp']})" if show_legend else None)
        ax.scatter(e['y1'], e['P_kPa'], facecolors='none', edgecolors='black', s=28,
                   marker='s', linewidth=1.0, zorder=5,
                   label='exp y₁' if show_legend else None)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f'$x_1$, $y_1$  ({sr["label"].split(" + ")[0]})')
        ax.set_ylabel('P [kPa]')
        ax.set_title(f'{sr["label"]}\n@ {sr["T_K"]:.1f} K  ({sr["category"]})',
                     fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Make sr objects properly accessible (sys_rec dicts already match)
    sr_by_label = {sr['label']: sr for sr in system_results}

    # ----- Figure 9: 6-panel representative -----
    print("  Figure 9: 6-panel representative ...")
    rep6_labels = ['benzene + cyclohexane', 'acetone + n-hexane', 'ethanol + water',
                   'acetone + water', 'water + acetic acid', 'chloroform + acetone']
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for i, lbl in enumerate(rep6_labels):
        if lbl not in sr_by_label:
            print(f"  WARN: {lbl} missing"); continue
        plot_pxy(axes.flat[i], sr_by_label[lbl], ['A', 'B'], show_legend=True)
        axes.flat[i].text(-0.10, 1.04, f'({chr(ord("a")+i)})',
                          transform=axes.flat[i].transAxes,
                          fontsize=12, fontweight='bold', va='top')
        axes.flat[i].legend(loc='best', fontsize=8.5)
    fig.suptitle('Representative VLE P-x-y diagrams: Setup B (this work) vs Setup A (commercial reference)\n'
                 'Filled circles = experimental (x₁, P); open squares = (y₁, P).  Lines: solid = bubble-P; faded = dew-P',
                 fontsize=12, fontweight='bold', y=1.005)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_vle_pxy_representative.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_vle_pxy_representative.png/.pdf'}")

    # ----- Figure 10: categorical bars -----
    print("  Figure 10: categorical bars ...")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cats = CATEGORIES + ['Overall']
    ns   = [cat_summary[c]['n_systems'] for c in CATEGORIES] + [overall['n_systems']]
    x = np.arange(len(cats))
    width = 0.2
    for i, s in enumerate('ABCD'):
        vals = [cat_summary[c]['AARD_P'][s] for c in CATEGORIES] + [overall['AARD_P_mean'][s]]
        bars = ax.bar(x + (i - 1.5) * width, vals, width,
                      color=COL[s], label=f'Setup {s}',
                      edgecolor='black' if s == 'B' else 'none',
                      linewidth=1.8 if s == 'B' else 0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.15, f'{v:.1f}',
                    ha='center', va='bottom', fontsize=7.5,
                    fontweight='bold' if s == 'B' else 'normal')
    for i, (xi, n) in enumerate(zip(x, ns)):
        ax.text(xi, 1.07, f'n_sys = {n}', ha='center', fontsize=8.5,
                transform=ax.get_xaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Mean AARD-P (%)')
    ax.set_ylim(0, max(max(cat_summary[c]['AARD_P'][s] for c in CATEGORIES for s in 'ABCD'),
                       max(overall['AARD_P_mean'][s] for s in 'ABCD')) * 1.18)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_title('Categorical AARD-P performance by chemistry class', fontsize=11)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_vle_categorical_summary.{ext}', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_vle_categorical_summary.png/.pdf'}")

    # ----- Figure 11: all 12 (SI) -----
    print("  Figure 11 (SI): all 12 P-x-y ...")
    fig, axes = plt.subplots(3, 4, figsize=(22, 14))
    for i, sr in enumerate(system_results):
        ax = axes.flat[i]
        plot_pxy(ax, sr, ['A', 'B', 'C', 'D'], show_legend=False)
        ax.text(-0.10, 1.05, f'({chr(ord("a")+i)})', transform=ax.transAxes,
                fontsize=11, fontweight='bold')
    # put a shared legend
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([], [], color=COL['A'], ls=LS['A'], lw=2, label='Setup A: Bell + Hsieh'),
        Line2D([], [], color=COL['B'], ls=LS['B'], lw=2.5, label='Setup B: Our + Refit ★'),
        Line2D([], [], color=COL['C'], ls=LS['C'], lw=2, label='Setup C: Our + Hsieh'),
        Line2D([], [], color=COL['D'], ls=LS['D'], lw=2, label='Setup D: Bell + Refit'),
        Line2D([], [], marker='o', color='black', mfc='black', mec='white', lw=0, label='exp (x₁, P)'),
        Line2D([], [], marker='s', color='black', mfc='none', mec='black', lw=0, label='exp (y₁, P)'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', ncol=6,
               bbox_to_anchor=(0.5, 1.02), fontsize=10, frameon=True)
    fig.suptitle('All 12 VLE binary systems — 4-way P-x-y comparison', fontsize=13,
                 fontweight='bold', y=1.005)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(FIG / f'fig_vle_pxy_all_systems_SI.{ext}', dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'fig_vle_pxy_all_systems_SI.png/.pdf'}")

    # ---------- Tables ----------
    print("\n[6/7] Tables ...")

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
                           .replace('°', '$^\\circ$').replace('σ', '$\\sigma$')
                           .replace('−', '$-$'))
                cells.append(v)
            s += " & ".join(cells) + " \\\\\n"
        s += "\\hline\n\\end{tabular}\n\\end{table}\n"
        return s

    # Table 8 — categorical
    tbl8 = []
    for cat in CATEGORIES:
        cs = cat_summary[cat]
        if cs['n_systems'] == 0: continue
        a = cs['AARD_P']
        tbl8.append({
            'Category': cat, 'n_sys': cs['n_systems'],
            'A': f"{a['A']:.2f}",
            'B ★': f"{a['B']:.2f}",
            'C': f"{a['C']:.2f}",
            'D': f"{a['D']:.2f}",
            'B/A': f"{a['B']/a['A']:.2f}×",
        })
    tbl8.append({
        'Category': 'Overall (12 systems)',
        'n_sys': overall['n_systems'],
        'A': f"{overall['AARD_P_mean']['A']:.2f}",
        'B ★': f"{overall['AARD_P_mean']['B']:.2f}",
        'C': f"{overall['AARD_P_mean']['C']:.2f}",
        'D': f"{overall['AARD_P_mean']['D']:.2f}",
        'B/A': f"{overall['B_over_A_AARD_P']:.2f}×",
    })
    tbl8_df = pd.DataFrame(tbl8)
    tbl8_df.to_csv(TABLE_DIR / 'table_vle_categorical.csv', index=False)
    (TABLE_DIR / 'table_vle_categorical.tex').write_text(
        df_to_latex(tbl8_df,
            caption='Categorical VLE performance (mean AARD-P, \\%) over 12 binary'
                    ' systems grouped into five COSMO-SAC chemistry classes.'
                    ' Setup B is the proposed open-source pipeline (PySCF $\\sigma$-profile + sequential refit).',
            label='tab:vle_categorical'))
    print(f"  {TABLE_DIR / 'table_vle_categorical.csv/.tex'}")

    # Table 9 — per-system
    tbl9 = []
    for sr in system_results:
        tbl9.append({
            'System':   sr['label'],
            'Category': sr['category'],
            'T (K)':    f"{sr['T_K']:.1f}",
            'n_exp':    sr['n_exp'],
            'A AARD-P': f"{sr['setups']['A']['AARD_P_pct']:.1f}",
            'B AARD-P ★': f"{sr['setups']['B']['AARD_P_pct']:.1f}",
            'C AARD-P': f"{sr['setups']['C']['AARD_P_pct']:.1f}",
            'D AARD-P': f"{sr['setups']['D']['AARD_P_pct']:.1f}",
            'A AAD-y1': f"{sr['setups']['A']['AAD_y1_x100']:.2f}",
            'B AAD-y1': f"{sr['setups']['B']['AAD_y1_x100']:.2f}",
            'C AAD-y1': f"{sr['setups']['C']['AAD_y1_x100']:.2f}",
            'D AAD-y1': f"{sr['setups']['D']['AAD_y1_x100']:.2f}",
        })
    tbl9_df = pd.DataFrame(tbl9)
    tbl9_df.to_csv(TABLE_DIR / 'table_vle_per_system_SI.csv', index=False)
    (TABLE_DIR / 'table_vle_per_system_SI.tex').write_text(
        df_to_latex(tbl9_df,
            caption='Per-system VLE performance for all 12 binary systems.'
                    ' AARD-P in \\%, AAD-y1 in mole-fraction $\\times$ 100.',
            label='tab:vle_per_system'))
    print(f"  {TABLE_DIR / 'table_vle_per_system_SI.csv/.tex'}")

    # ---------- Summary ----------
    print("\n" + "=" * 70)
    print("SECTION 4.4 SUMMARY")
    print("=" * 70)
    print(f"\n  Systems: {overall['n_systems']}, total experimental records: {overall['n_records_total']}")
    print(f"\n  Overall mean AARD-P:  A = {overall['AARD_P_mean']['A']:.2f}%   "
          f"B = {overall['AARD_P_mean']['B']:.2f}% ★   "
          f"C = {overall['AARD_P_mean']['C']:.2f}%   "
          f"D = {overall['AARD_P_mean']['D']:.2f}%")
    print(f"  Overall mean AAD-y1:  A = {overall['AAD_y1_mean']['A']:.2f}    "
          f"B = {overall['AAD_y1_mean']['B']:.2f} ★    "
          f"C = {overall['AAD_y1_mean']['C']:.2f}    "
          f"D = {overall['AAD_y1_mean']['D']:.2f}")
    print(f"  B/A = {overall['B_over_A_AARD_P']:.3f}")
    print(f"\n  Outputs:")
    print(f"    {SEC / 'section_4_4_stats.json'}")
    print(f"    {SEC / 'vle_per_system_results.csv'}")
    print(f"    {SEC / 'antoine_constants.csv'}")
    print(f"    {SEC / 'vle_curves_4way.json'}")
    for f in sorted(TABLE_DIR.glob('*')): print(f"    {f}")
    for f in sorted(FIG.glob('*')): print(f"    {f}")
    print(f"\n  Experimental data CSVs: {len(list(EXP_DIR.glob('*.csv')))} files in {EXP_DIR}")
