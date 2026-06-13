"""Compare our σ-profiles vs Bell et al. UD reference for 5 validation mols."""
import os, sys, json, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles')
import to_sigma

REF_DIR = '/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles/UD/sigma3'
OUR_DIR = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/cosmo_outputs/validation'
OUT_DIR = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/sigma_profiles'


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # (CID, name, InChIKey)
    MOLS = [
        (962, 'water',    'XLYOFNOQVPJJNP-UHFFFAOYSA-N'),
        (887, 'methanol', 'OKKJLVBELUTLKV-UHFFFAOYSA-N'),
        (702, 'ethanol',  'LFQSCWFLJHTTHZ-UHFFFAOYSA-N'),
        (180, 'acetone',  'CSCPPACGZOOCGX-UHFFFAOYSA-N'),
        (241, 'benzene',  'UHOVQNZJYSORNB-UHFFFAOYSA-N'),
    ]

    def read_ref_sigma(path):
        """Read a UD sigma3 file -> (sigmas, psigmaA: dict {nhb,OH,OT})."""
        sigmas, vals = [], []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'): continue
                parts = line.split()
                sigmas.append(float(parts[0]))
                vals.append(float(parts[1]))
        sigmas = np.array(sigmas)
        vals = np.array(vals)
        n = len(sigmas) // 3
        assert len(sigmas) == 3 * n, f"unexpected length {len(sigmas)}"
        return (sigmas[:n],
                {'nhb': vals[0:n], 'OH': vals[n:2*n], 'OT': vals[2*n:3*n]})

    def get_our_sigma(cosmo_path):
        out = to_sigma.read_Dmol3(inpath=cosmo_path, num_profiles=3, averaging='Hsieh')
        sigmas = np.asarray(out.sigmas)
        nhb = np.asarray(out.psigmaA_nhb) if out.psigmaA_nhb is not None else np.zeros_like(sigmas)
        OH  = np.asarray(out.psigmaA_OH)  if out.psigmaA_OH  is not None else np.zeros_like(sigmas)
        OT  = np.asarray(out.psigmaA_OT)  if out.psigmaA_OT  is not None else np.zeros_like(sigmas)
        return sigmas, {'nhb': nhb, 'OH': OH, 'OT': OT}, out

    def moments(sigmas, psA):
        """0th, 1st, 2nd moments and total area."""
        A = psA.sum()
        if A == 0: return {'A': 0.0, 'mean': float('nan'), 'var': float('nan')}
        mean = (sigmas * psA).sum() / A
        var = ((sigmas - mean)**2 * psA).sum() / A
        return {'A': float(A), 'mean': float(mean), 'var': float(var)}

    PASS_LINF = 0.5     # per-bin Å²
    PASS_AREA = 0.02    # 2% total area

    print(f"{'cid':>5} {'name':>10} {'profile':>4}  "
          f"{'sumA_ref':>10} {'sumA_us':>10} {'dA_%':>7}  "
          f"{'L1':>8} {'L2':>8} {'Linf':>8}  {'verdict'}")

    results = {}
    for cid, name, key in MOLS:
        ref_path = os.path.join(REF_DIR, f"{key}.sigma")
        our_cosmo = os.path.join(OUR_DIR, f"{cid}.cosmo")
        if not os.path.exists(ref_path):
            print(f"  cid={cid} {name}: REFERENCE MISSING ({ref_path})")
            continue
        if not os.path.exists(our_cosmo):
            print(f"  cid={cid} {name}: OUR FILE MISSING ({our_cosmo})")
            continue

        sg_ref, ref = read_ref_sigma(ref_path)
        sg_us, us, our_meta = get_our_sigma(our_cosmo)
        assert np.allclose(sg_ref, sg_us, atol=1e-6), "sigma grids differ!"

        rec = {'cid': cid, 'name': name, 'inchikey': key,
               'profiles': {}}
        overall_pass = True
        for prof in ['nhb', 'OH', 'OT']:
            ref_p = ref[prof]; our_p = us[prof]
            diff = our_p - ref_p
            L1 = float(np.abs(diff).sum())
            L2 = float(np.sqrt((diff**2).sum()))
            Linf = float(np.abs(diff).max())
            m_ref = moments(sg_ref, ref_p)
            m_us = moments(sg_us, our_p)
            dA_pct = 100.0 * (m_us['A'] - m_ref['A']) / max(m_ref['A'], 1e-10) if m_ref['A'] > 0 else float('nan')
            # Skip "pass" assessment for empty profiles (e.g. no OH/OT for benzene)
            empty = (m_ref['A'] < 1e-6 and m_us['A'] < 1e-6)
            if empty:
                verdict = 'empty (both)'
            else:
                ok_inf = Linf < PASS_LINF
                ok_area = abs(dA_pct) < 2.0 if not np.isnan(dA_pct) else False
                verdict = '✅' if (ok_inf and ok_area) else '❌'
                if not (ok_inf and ok_area):
                    overall_pass = False

            rec['profiles'][prof] = {
                'L1': L1, 'L2': L2, 'Linf': Linf,
                'sumA_ref': m_ref['A'], 'sumA_us': m_us['A'], 'dA_pct': dA_pct,
                'mean_ref': m_ref['mean'], 'mean_us': m_us['mean'],
                'var_ref': m_ref['var'], 'var_us': m_us['var'],
                'verdict': verdict,
            }
            print(f"{cid:>5} {name:>10} {prof:>4}  "
                  f"{m_ref['A']:>10.3f} {m_us['A']:>10.3f} {dA_pct:>+6.1f}%  "
                  f"{L1:>8.3f} {L2:>8.3f} {Linf:>8.3f}  {verdict}")
        rec['overall_pass'] = overall_pass
        results[cid] = rec

        # Plot overlay
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
        for ax, prof in zip(axes, ['nhb', 'OH', 'OT']):
            ax.plot(sg_ref, ref[prof], 'o-', mfc='none', label='Bell ref (UD)', color='C0')
            ax.plot(sg_us,  us[prof],  's-', mfc='none', label='ours (BP86/SVP)', color='C3')
            ax.set_xlabel(r'$\sigma$  [e/$\AA^2$]')
            ax.set_ylabel(r'$p(\sigma)A$  [$\AA^2$]')
            ax.set_title(f'{prof.upper()}')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f'cid={cid}  {name}  (heavy={our_meta.df_atom.shape[0]-len([1 for x in our_meta.df_atom["atom"] if str(x).strip()=="H"])} heavy)')
        fig.tight_layout()
        plot_path = os.path.join(OUT_DIR, f'compare_{cid}_{name}.png')
        fig.savefig(plot_path, dpi=120)
        plt.close(fig)
        print(f"     plot: {plot_path}")

    # Save full results
    with open(os.path.join(OUT_DIR, 'comparison_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Overall verdict ===")
    all_pass = all(r['overall_pass'] for r in results.values())
    print(f"All 5 mols pass thresholds (Linf<{PASS_LINF}, dA<{100*PASS_AREA:.0f}%): "
          f"{'✅ YES' if all_pass else '❌ NO'}")
    for cid, r in results.items():
        failed = [p for p, d in r['profiles'].items() if d['verdict'] == '❌']
        if failed:
            print(f"  cid={cid} {r['name']}: failed {failed}")
