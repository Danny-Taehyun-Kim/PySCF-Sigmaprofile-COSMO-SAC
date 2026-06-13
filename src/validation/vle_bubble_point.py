"""Phase C-4 Step 4b-1: Bubble-point P-x-y for 8 representative VLE systems.

Each system: 1 isothermal NIST set + 4 COSMO-SAC predictions (Setups A/B/C/D).
P_sat from hardcoded Antoine constants (well-established for the 10 compounds).
Outputs paper-grade figures + AARD-P table.
"""
import sys, time, json
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/build')
import cCOSMO
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo')
OUT  = ROOT / 'refit_data/vle_evaluation'
FIG  = ROOT / 'figures'


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    SIGMA_DIR_PYSCF = ROOT / 'sigma_profiles/main'
    BELL_COMPLIST   = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/complist.txt')
    BELL_SIGMA_DIR  = Path('/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/sigma3')

    # ---------- Antoine constants (log10(P/mmHg) = A - B/(T_C + C); T in Celsius) ----------
    # Source: NIST WebBook / Yaws (well-vetted ranges)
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
    }

    def p_sat_kPa(cas, T_K):
        """Antoine. log10(P/mmHg) = A - B/(T_C + C). 1 mmHg = 0.133322 kPa."""
        a = ANTOINE[cas]
        T_C = T_K - 273.15
        P_mmHg = 10 ** (a['A'] - a['B'] / (T_C + a['C']))
        return P_mmHg * 0.133322

    # ---------- COSMO-SAC parameter sets ----------
    HSIEH = dict(AES=6525.69, BES=1.4859e8, c_OH_OH=4013.78, c_OH_OT=3016.43, c_OT_OT=932.31)
    with open(ROOT / 'refit_data/refit_results/sequential_final_params.json') as f:
        REFIT_J = json.load(f)['final_params']
    REFIT = dict(AES=REFIT_J['A_ES'], BES=REFIT_J['B_ES'],
                 c_OH_OH=REFIT_J['c_OH_OH'], c_OH_OT=REFIT_J['c_OH_OT'], c_OT_OT=REFIT_J['c_OT_OT'])

    print('Hsieh defaults :', HSIEH)
    print('Refit          :', REFIT)

    # ---------- 8 representative systems ----------
    # (cas1, cas2, T_K, source_prefix, set_id, label) — set_id NOT unique across (source,system)
    SYSTEMS = [
        ('71-43-2',  '110-82-7', 333.15, 'TDE', 14095, 'benzene + cyclohexane'),
        ('142-82-5', '108-88-3', 298.15, 'TDE', 33416, 'n-heptane + toluene'),
        ('64-17-5',  '110-82-7', 303.15, 'TDE',  3123, 'ethanol + cyclohexane'),
        ('67-64-1',  '110-54-3', 293.15, 'TDE',  9034, 'acetone + n-hexane'),
        ('64-17-5',  '7732-18-5',323.15, 'TDE',  4226, 'ethanol + water'),
        ('67-56-1',  '7732-18-5',322.90, 'TDE',  7342, 'methanol + water'),
        ('67-64-1',  '7732-18-5',308.15, 'TDE',  9447, 'acetone + water'),
        ('67-63-0',  '7732-18-5',353.15, 'TDE',  8398, '2-propanol + water'),
    ]

    # ---------- Load databases ----------
    print('\n[1/5] Loading PySCF + Bell σ-profile DBs ...')
    master = pd.read_parquet(ROOT / 'refit_data/master_index.parquet')
    master_ok = master[master.sigma_status == 'ok']
    cas2cid = dict(zip(master_ok.cas_rn.astype(str), master_ok.cid.astype(int)))

    pyscf_db = cCOSMO.DirectImport()
    bell_db  = cCOSMO.DelawareProfileDatabase(str(BELL_COMPLIST), str(BELL_SIGMA_DIR))

    unique_cas = sorted({c for s in SYSTEMS for c in (s[0], s[1])})
    loaded_pyscf = []
    for cas in unique_cas:
        cid = cas2cid.get(cas)
        if cid is None:
            print(f'  PySCF miss: {cas}'); continue
        pyscf_db.add_profile(str(cid), str(SIGMA_DIR_PYSCF))
        loaded_pyscf.append(cas)
    print(f'  PySCF loaded:  {len(loaded_pyscf)}/{len(unique_cas)}')

    bell_names = {}
    for cas in unique_cas:
        n = bell_db.normalize_identifier(cas)
        bell_db.add_profile(n)
        bell_names[cas] = n
    print(f'  Bell  loaded:  {len(bell_names)}/{len(unique_cas)}')


    def apply_params(cosmo, p):
        c = cosmo.get_mutable_COSMO_constants()
        c.A_ES, c.B_ES = p['AES'], p['BES']
        c.c_OH_OH, c.c_OH_OT, c.c_OT_OT = p['c_OH_OH'], p['c_OH_OT'], p['c_OT_OT']


    def compute_pxy(cas1, cas2, T_K, db, params, x_grid):
        """P-x-y curve: modified Raoult's law with COSMO-SAC γ_i."""
        if isinstance(db, cCOSMO.DirectImport):
            names = [str(cas2cid[cas1]), str(cas2cid[cas2])]
        else:
            names = [bell_names[cas1], bell_names[cas2]]
        cosmo = cCOSMO.COSMO3(names, db)
        apply_params(cosmo, params)
        Ps1 = p_sat_kPa(cas1, T_K)
        Ps2 = p_sat_kPa(cas2, T_K)
        P, y1 = [], []
        for x1 in x_grid:
            z = np.array([x1, 1.0 - x1])
            lg = cosmo.get_lngamma(T_K, z)
            g1, g2 = float(np.exp(lg[0])), float(np.exp(lg[1]))
            Pt = x1 * g1 * Ps1 + (1.0 - x1) * g2 * Ps2
            P.append(Pt)
            y1.append(x1 * g1 * Ps1 / Pt)
        return np.array(P), np.array(y1)


    def compute_pxy_at_x(cas1, cas2, T_K, db, params, x1_arr):
        """Same as compute_pxy but for arbitrary x_arr (for AARD-P at experimental x)."""
        return compute_pxy(cas1, cas2, T_K, db, params, x1_arr)


    # ---------- Curves + experimental ----------
    print('\n[2/5] Computing P-x-y for 8 systems × 4 setups ...')
    vle_all = pd.read_parquet(OUT / 'vle_fair_filtered.parquet')

    results = {}  # label -> dict
    x_grid = np.linspace(0.001, 0.999, 51)

    setups = [
        ('A', 'Bell + Hsieh',  bell_db,  HSIEH),
        ('B', 'Our + Refit ★', pyscf_db, REFIT),
        ('C', 'Our + Hsieh',   pyscf_db, HSIEH),
        ('D', 'Bell + Refit',  bell_db,  REFIT),
    ]

    t0 = time.time()
    for cas1, cas2, T_K, src_pfx, set_id, label in SYSTEMS:
        sys_t0 = time.time()
        sys_rec = {'cas1': cas1, 'cas2': cas2, 'T_K': T_K, 'source_prefix': src_pfx,
                   'set_id': set_id, 'label': label}

        # Experimental — must match (source prefix, set_id) AND the cas pair (set_id not unique across systems)
        cas_pair_match = (
            ((vle_all['CAS1_fmt'] == cas1) & (vle_all['CAS2_fmt'] == cas2)) |
            ((vle_all['CAS1_fmt'] == cas2) & (vle_all['CAS2_fmt'] == cas1)))
        sub = vle_all[(vle_all['set_id'] == set_id)
                      & vle_all['source'].str.startswith(src_pfx)
                      & cas_pair_match].copy()
        # Orient so component1 == cas1
        swap = (sub['CAS1_fmt'] == cas2)
        if swap.any():
            sub.loc[swap, ['X1', 'Y1']] = 1.0 - sub.loc[swap, ['X1', 'Y1']].values
        sub = sub.sort_values('X1')
        sys_rec['exp'] = {'x1': sub.X1.to_numpy(), 'y1': sub.Y1.to_numpy(),
                          'P_kPa': sub.P_kPa.to_numpy()}

        # P_sat sanity
        Ps1 = p_sat_kPa(cas1, T_K); Ps2 = p_sat_kPa(cas2, T_K)
        sys_rec['psat'] = {'P1_kPa': Ps1, 'P2_kPa': Ps2}

        # Curves
        sys_rec['setups'] = {}
        for tag, _lab, db, params in setups:
            P_curve, y_curve = compute_pxy(cas1, cas2, T_K, db, params, x_grid)
            # At experimental x for AARD
            if len(sub):
                P_at_exp, _ = compute_pxy_at_x(cas1, cas2, T_K, db, params, sub.X1.to_numpy())
                mask = sub.P_kPa.to_numpy() > 0
                aard = float(np.mean(np.abs(P_at_exp[mask] - sub.P_kPa.to_numpy()[mask])
                                      / sub.P_kPa.to_numpy()[mask]) * 100)
            else:
                aard = float('nan')
            sys_rec['setups'][tag] = {'x1': x_grid, 'P': P_curve, 'y1': y_curve, 'aard_P': aard}

        results[label] = sys_rec
        print(f'  {label:40s}  exp n={len(sub):3d}  '
              + '  '.join([f"{t}={sys_rec['setups'][t]['aard_P']:5.1f}%" for t in 'ABCD'])
              + f'   ({time.time()-sys_t0:.1f}s)')
    print(f'  total: {time.time()-t0:.1f}s')

    # ---------- AARD-P table ----------
    print('\n[3/5] AARD-P summary table:')
    print(f"\n{'System':35s} {'T_K':>6s} {'n':>4s} {'A':>7s} {'B':>7s} {'C':>7s} {'D':>7s}")
    print('-' * 80)
    aard_rows = []
    for label, rec in results.items():
        n = len(rec['exp']['x1'])
        a = [rec['setups'][t]['aard_P'] for t in 'ABCD']
        print(f"{label:35s} {rec['T_K']:6.1f} {n:4d} "
              + ' '.join([f'{v:6.1f}%' for v in a]))
        aard_rows.append({'system': label, 'T_K': rec['T_K'], 'set_id': rec['set_id'], 'n': n,
                          'AARD_A': a[0], 'AARD_B': a[1], 'AARD_C': a[2], 'AARD_D': a[3]})
    print('-' * 80)
    mean_aard = {t: float(np.mean([r['setups'][t]['aard_P'] for r in results.values()
                                    if not np.isnan(r['setups'][t]['aard_P'])])) for t in 'ABCD'}
    print(f"{'MEAN':35s} {'':>6s} {'':>4s} "
          + ' '.join([f"{mean_aard[t]:6.1f}%" for t in 'ABCD']))

    # ---------- Figure 1: 2x4 grid, A vs B (paper main) ----------
    print('\n[4/5] Plotting figures ...')
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for ax, (label, rec) in zip(axes.flat, results.items()):
        exp = rec['exp']
        # Two-axis: P vs x1 (filled), and y1 vs x1 (open) — for clarity, only P
        if len(exp['x1']):
            ax.scatter(exp['x1'], exp['P_kPa'], c='black', s=30, zorder=5,
                       label=f"NIST exp (n={len(exp['x1'])})", marker='o', edgecolor='white', linewidth=0.5)
            ax.scatter(exp['y1'], exp['P_kPa'], c='black', s=30, zorder=5,
                       marker='s', facecolor='none', linewidth=1.2)
        for tag, color, lstyle, lab in [
            ('A', '#888888', '--', f"A: Bell+Hsieh  AARD={rec['setups']['A']['aard_P']:.1f}%"),
            ('B', '#d62728', '-',  f"B: Our+Refit★  AARD={rec['setups']['B']['aard_P']:.1f}%"),
        ]:
            s = rec['setups'][tag]
            ax.plot(s['x1'], s['P'], color=color, linestyle=lstyle, lw=2, label=lab)
            ax.plot(s['y1'], s['P'], color=color, linestyle=lstyle, lw=2, alpha=0.6)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f'x₁, y₁  ({rec["label"].split(" + ")[0]})', fontsize=10)
        ax.set_ylabel('P [kPa]', fontsize=10)
        ax.set_title(f"{rec['label']}  @ {rec['T_K']:.1f} K", fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='best')
    fig.suptitle('VLE bubble-point predictions — open-source PySCF+Refit (B, red) vs Bell+Hsieh (A, gray)\n'
                 'Filled circles = experimental (x₁, P);   open squares = (y₁, P)',
                 fontsize=12, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(FIG / 'vle_8systems_A_vs_B.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'vle_8systems_A_vs_B.png'}")

    # ---------- Figure 2: 2x4 grid, all 4 setups (SI) ----------
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    colors_4 = {'A': '#888888', 'B': '#d62728', 'C': '#1f77b4', 'D': '#ff7f0e'}
    styles_4 = {'A': '--', 'B': '-', 'C': ':', 'D': '-.'}
    labels_4 = {'A': 'A: Bell+Hsieh', 'B': 'B: Our+Refit★',
                'C': 'C: Our+Hsieh',  'D': 'D: Bell+Refit'}
    for ax, (label, rec) in zip(axes.flat, results.items()):
        exp = rec['exp']
        if len(exp['x1']):
            ax.scatter(exp['x1'], exp['P_kPa'], c='black', s=25, zorder=5,
                       label='exp (x₁,P)', marker='o', edgecolor='white', linewidth=0.5)
            ax.scatter(exp['y1'], exp['P_kPa'], c='black', s=25, zorder=5,
                       marker='s', facecolor='none', linewidth=1.0)
        for tag in 'ABCD':
            s = rec['setups'][tag]
            ax.plot(s['x1'], s['P'], color=colors_4[tag], linestyle=styles_4[tag], lw=1.6,
                    label=f"{labels_4[tag]}  ({s['aard_P']:.1f}%)")
            ax.plot(s['y1'], s['P'], color=colors_4[tag], linestyle=styles_4[tag], lw=1.6, alpha=0.4)
        ax.set_xlim(0, 1)
        ax.set_xlabel(f'x₁, y₁  ({rec["label"].split(" + ")[0]})', fontsize=10)
        ax.set_ylabel('P [kPa]', fontsize=10)
        ax.set_title(f"{rec['label']}  @ {rec['T_K']:.1f} K", fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc='best')
    fig.suptitle('VLE bubble-point — all 4 setups (AARD-P at experimental x₁)',
                 fontsize=12, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(FIG / 'vle_8systems_4way.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  {FIG / 'vle_8systems_4way.png'}")

    # ---------- Save records ----------
    print('\n[5/5] Saving outputs ...')
    aard_df = pd.DataFrame(aard_rows)
    aard_df.to_csv(OUT / 'vle_bubble_aard.csv', index=False)
    print(f"  {OUT / 'vle_bubble_aard.csv'}")

    # JSON summary (arrays → lists)
    summary = {
        'systems': [],
        'mean_AARD_P_pct': mean_aard,
        'hsieh_defaults': HSIEH,
        'refit_params':   REFIT,
    }
    for label, rec in results.items():
        e = rec['exp']
        s = {tag: {'x1': rec['setups'][tag]['x1'].tolist(),
                   'P':  rec['setups'][tag]['P'].tolist(),
                   'y1': rec['setups'][tag]['y1'].tolist(),
                   'aard_P': rec['setups'][tag]['aard_P']} for tag in 'ABCD'}
        summary['systems'].append({
            'label': label, 'cas1': rec['cas1'], 'cas2': rec['cas2'],
            'T_K': rec['T_K'], 'set_id': rec['set_id'],
            'psat': rec['psat'],
            'exp': {'x1': e['x1'].tolist(), 'y1': e['y1'].tolist(), 'P_kPa': e['P_kPa'].tolist()},
            'setups': s,
        })
    with open(OUT / 'vle_bubble_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"  {OUT / 'vle_bubble_summary.json'}")

    print('\n' + '=' * 70)
    print(f'✅ Phase C-4 Step 4b-1 COMPLETE')
    print(f"   Mean AARD-P:  A={mean_aard['A']:.1f}%  B={mean_aard['B']:.1f}%  "
          f"C={mean_aard['C']:.1f}%  D={mean_aard['D']:.1f}%")
    print('=' * 70)
