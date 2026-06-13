"""Compare DF on vs DF off for 5 validation mols + 2 larger pilot mols.
Measures speedup AND σ-profile self-consistency (DF should match no-DF closely)."""
import os, sys, json, time
import numpy as np

from pyscf import gto, dft, solvent
from pyscf.solvent import pcm
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/scripts')
from pubchemqc_to_cosmo_bp86 import write_dmol3_cosmo_file, build_mol
sys.path.insert(0, '/fs/ess/PAS3236/t3hot/external/COSMOSAC/profiles')
import to_sigma

# Klamt radii (Å) for cavity construction, taken from DMol3 / COSMO-RS literature
# (Klamt and Schuurmann 1993; Klamt et al. JPC-A 1998 102:5074). Other elements
# fall back to PySCF's modified_Bondi defaults.
BOHR = 0.529177210903
_KLAMT_A = {1: 1.30, 6: 2.00, 7: 1.83, 8: 1.72, 9: 1.72,
            15: 2.106, 16: 2.16, 17: 2.05}


def _make_klamt_bohr_table():
    """104-element Bohr array: Klamt radii for HCNOFPSCl, Bondi defaults elsewhere."""
    base = pcm.modified_Bondi.copy()
    for z, r_A in _KLAMT_A.items():
        base[z] = r_A / BOHR
    return base


KLAMT_BOHR = _make_klamt_bohr_table()

# Use small validation set + 2 larger ones from pilot (for DF speedup measurement)
TEST_CIDS = [962, 887, 702, 180, 241,    # water..benzene
             42, 166]                     # heavy=15 (C9H10O6), heavy=17 (C9H13N5O3) from pilot

OUT_DIR = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/cosmo_outputs/df_validation'


def run_one(record, out_path, use_df=False, basis='def2-SVP'):
    mol = build_mol(record, basis=basis, verbose=0)
    mf = dft.RKS(mol, xc='BP86')
    if use_df:
        mf = mf.density_fit()  # auxiliary basis chosen automatically (def2-universal-jkfit for def2 basis)
    mf = solvent.PCM(mf)
    mf.with_solvent.method = 'COSMO'
    mf.with_solvent.eps = float('inf')
    mf.with_solvent.radii_table = KLAMT_BOHR
    mf.with_solvent.vdw_scale = 1.0
    t0 = time.time()
    e = mf.kernel()
    scf_s = time.time() - t0
    if not mf.converged:
        return None
    write_dmol3_cosmo_file(out_path, mf)
    return {'scf_s': scf_s, 'e_tot': float(e), 'aux': str(getattr(mf, 'auxbasis', None))}


def get_sigma(cosmo_path):
    out = to_sigma.read_Dmol3(inpath=cosmo_path, num_profiles=3, averaging='Hsieh')
    sg = np.asarray(out.sigmas)
    nhb = np.asarray(out.psigmaA_nhb) if out.psigmaA_nhb is not None else np.zeros_like(sg)
    OH  = np.asarray(out.psigmaA_OH)  if out.psigmaA_OH  is not None else np.zeros_like(sg)
    OT  = np.asarray(out.psigmaA_OT)  if out.psigmaA_OT  is not None else np.zeros_like(sg)
    return sg, {'nhb': nhb, 'OH': OH, 'OT': OT}


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load records
    records = {}
    with open('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/data/filtered_500k.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if r['cid'] in TEST_CIDS:
                records[r['cid']] = r
                if len(records) == len(TEST_CIDS): break

    print(f"=== DF on/off comparison (Klamt radii, BP86/def2-SVP) ===")
    print(f"{'cid':>5} {'name':>10} {'heavy':>5}  {'no-DF (s)':>10} {'DF (s)':>8} {'speedup':>8}  "
          f"{'ΔE [Ha]':>10} {'NHB L∞':>8} {'OH L∞':>7} {'OT L∞':>7}")

    results = []
    for cid in TEST_CIDS:
        rec = records[cid]
        name_map = {962:'water', 887:'methanol', 702:'ethanol', 180:'acetone',
                    241:'benzene', 42:'C9H10O6', 166:'C9H13N5O3'}
        name = name_map.get(cid, str(cid))

        # No DF
        nodf = os.path.join(OUT_DIR, f'{cid}_nodf.cosmo')
        r_off = run_one(rec, nodf, use_df=False)
        # With DF
        df = os.path.join(OUT_DIR, f'{cid}_df.cosmo')
        r_on = run_one(rec, df, use_df=True)

        if r_off is None or r_on is None:
            print(f"  cid={cid} {name}: SCF FAIL — skipping")
            continue

        sg_off, sig_off = get_sigma(nodf)
        sg_on,  sig_on  = get_sigma(df)
        # L∞ per profile
        Linf_n = float(np.abs(sig_on['nhb'] - sig_off['nhb']).max())
        Linf_o = float(np.abs(sig_on['OH']  - sig_off['OH']).max())
        Linf_t = float(np.abs(sig_on['OT']  - sig_off['OT']).max())
        # Total area diff
        A_off = sum(sig_off[p].sum() for p in ['nhb','OH','OT'])
        A_on  = sum(sig_on[p].sum() for p in ['nhb','OH','OT'])
        dA_pct = 100*(A_on - A_off)/max(A_off,1e-10)

        speedup = r_off['scf_s'] / r_on['scf_s']
        dE = r_on['e_tot'] - r_off['e_tot']
        print(f"{cid:>5} {name:>10} {rec['heavy_atom_count']:>5}  "
              f"{r_off['scf_s']:>10.1f} {r_on['scf_s']:>8.1f} {speedup:>7.2f}x  "
              f"{dE:>+10.6f} {Linf_n:>8.4f} {Linf_o:>7.4f} {Linf_t:>7.4f}")

        results.append({
            'cid': cid, 'name': name, 'heavy': rec['heavy_atom_count'],
            'scf_off': r_off['scf_s'], 'scf_on': r_on['scf_s'], 'speedup': speedup,
            'dE': dE,
            'A_off': A_off, 'A_on': A_on, 'dA_pct': dA_pct,
            'Linf_nhb': Linf_n, 'Linf_OH': Linf_o, 'Linf_OT': Linf_t,
        })

    # Summary
    if results:
        avg_speed = np.mean([r['speedup'] for r in results])
        max_dE = max(abs(r['dE']) for r in results)
        max_dA = max(abs(r['dA_pct']) for r in results)
        max_Linf = max(max(r['Linf_nhb'], r['Linf_OH'], r['Linf_OT']) for r in results)
        print(f"\n=== Summary across {len(results)} mols ===")
        print(f"  speedup mean:       {avg_speed:.2f}×  (range {min(r['speedup'] for r in results):.2f}-{max(r['speedup'] for r in results):.2f})")
        print(f"  max |ΔE|:           {max_dE:.6f} Ha")
        print(f"  max |ΔA|:           {max_dA:.4f} %")
        print(f"  max σ-prof L∞:      {max_Linf:.4f} Å² per bin")

        # Decision criteria
        print(f"\n=== Decision ===")
        if max_Linf < 0.05 and max_dA < 0.5:
            print(f"  ✅ DF accuracy OK (max L∞ {max_Linf:.4f} < 0.05, max ΔA {max_dA:.3f}% < 0.5%) → adopt DF for {avg_speed:.1f}× speedup")
        elif max_Linf < 0.5 and max_dA < 1.0:
            print(f"  ⚠️ DF marginal (L∞ {max_Linf:.3f}, ΔA {max_dA:.2f}%) — could adopt with safety margin")
        else:
            print(f"  ❌ DF degrades σ-profile too much (L∞ {max_Linf:.3f}, ΔA {max_dA:.2f}%) — reject")

    with open('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/sigma_profiles/df_comparison.json', 'w') as f:
        json.dump(results, f, indent=2, default=float)
