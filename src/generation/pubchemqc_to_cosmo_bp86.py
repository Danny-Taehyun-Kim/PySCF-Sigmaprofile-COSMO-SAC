"""PubChemQC -> PySCF BP86/def2-SVP -> COSMO(eps=inf) -> DMol3-style .cosmo

Input:  filtered_500k.jsonl record (selected by --cid or --line-index)
Output: <cid>.cosmo in DMol3 format compatible with Bell et al. to_sigma.py
        (header contains "DMol3/COSMO Results", segment coords in Bohr,
        segment column 'charge' is raw charge [e]; sigma is recomputed by parser)

No geometry optimization. Coordinates are taken AS-IS from PubChemQC (PM6 minima).
"""
import os, sys, json, time, argparse, traceback

import numpy as np
from pyscf import gto, dft, solvent
from pyscf.solvent import cosmors

BOHR_TO_ANG = 0.529177210903
ELEM = {1:'H',6:'C',7:'N',8:'O',9:'F',15:'P',16:'S',17:'Cl'}


def write_dmol3_cosmo_file(filename, mf, atom_labels=None):
    """Write DMol3-style .cosmo from a PySCF SCF object with PCM/COSMO solvent.
    Format mirrors `smiles_to_sigma_pyscf_Dmol3_style_noOpt.py` (proven compatible
    with Bell et al. to_sigma.py)."""
    ps = cosmors.get_pcm_parameters(mf)

    f_eps = ps["pcm_data"]["f_eps"]
    n_segments = ps["pcm_data"]["n_segments"]
    area_bohr2 = ps["pcm_data"]["area"]
    vol_bohr3 = ps["pcm_data"]["volume"]
    A_tot = area_bohr2 * (BOHR_TO_ANG**2)
    V_tot = vol_bohr3 * (BOHR_TO_ANG**3)

    E_tot = ps["energies"]["e_tot"]
    E_diel = ps["energies"]["e_diel"]

    seg_idx = np.array(ps["segments"]["segment_index"], int)
    seg_atom = np.array(ps["segments"]["atom_index"], int)
    seg_x = np.array(ps["segments"]["x"], float)   # Bohr
    seg_y = np.array(ps["segments"]["y"], float)
    seg_z = np.array(ps["segments"]["z"], float)
    seg_q = np.array(ps["segments"]["charge_corr"], float)   # raw charge [e]
    seg_area_bohr2 = np.array(ps["segments"]["area"], float)
    seg_area_A2 = seg_area_bohr2 * (BOHR_TO_ANG**2)
    seg_pot = np.array(ps["segments"]["potential"], float) / BOHR_TO_ANG

    sum_q = float(seg_q.sum())

    # PySCF's switch_h() near-zeros out segments at vdW-sphere intersections.
    # Drop any whose area would round to 0.00000 in our 5-decimal format
    # (these cause 0/0=NaN in COSMO-SAC parsers' Hsieh averaging).
    keep = seg_area_A2 >= 5e-6
    if not keep.all():
        seg_atom = seg_atom[keep]
        seg_x, seg_y, seg_z = seg_x[keep], seg_y[keep], seg_z[keep]
        seg_q = seg_q[keep]
        seg_area_A2 = seg_area_A2[keep]
        seg_pot = seg_pot[keep]
        seg_idx = np.arange(1, keep.sum() + 1)
        n_segments = int(keep.sum())

    atom_idx = np.array(ps["atoms"]["atom_index"], int)
    # PySCF mol.atom_coords() (which feeds ps['atoms']['x/y/z']) returns Bohr;
    # the DMol3 atom block is documented in Å, so convert.
    coords_A = np.vstack([ps["atoms"]["x"], ps["atoms"]["y"], ps["atoms"]["z"]]).T * BOHR_TO_ANG
    elems = [e.title() for e in ps["atoms"]["element"]]
    rad_bohr = np.array(ps["atoms"]["radius"], float)
    rad_A = rad_bohr * BOHR_TO_ANG

    Natm = len(atom_idx)
    if atom_labels is None:
        ctr = {}
        atom_labels = []
        for el in elems:
            ctr[el] = ctr.get(el, 0) + 1
            atom_labels.append(f"{el}{ctr[el]}")

    atom_charge = np.zeros(Natm, float)
    atom_area = np.zeros(Natm, float)
    for i_seg, i_atom in enumerate(seg_atom):
        ai = i_atom - 1
        atom_charge[ai] += seg_q[i_seg]
        atom_area[ai] += seg_area_A2[i_seg]
    atom_sigma = np.where(atom_area > 0, atom_charge / atom_area, 0.0)

    with open(filename, "w") as f:
        f.write("  text \n\n")
        f.write("   DMol3/COSMO Results \n\n\n")
        f.write("                    COSMO input \n\n")
        f.write(f"  Dielectric Constant                   = infinity\n")
        f.write(f"  Basic Grid Size                       = {n_segments:5d}\n")
        f.write(f"  Number of Segments                    = {n_segments:5d}\n")
        f.write(f"  Solvent Radius                        =  1.30\n")
        f.write(f"  A - Matrix Cutoff                     =  7.00\n")
        f.write(f"  Radius Increment                      =  0.00\n")
        f.write(f"  Non-Electrostatic Energy = A+B*area   \n")
        f.write(f"  A   =  0.00000    B  =  0.00000\n\n\n")
        f.write("=====================================================\n\n")
        f.write(f"  Total energy (a.u.)               = {E_tot:16.6f}\n\n")
        f.write(f"  Dielectric energy (a.u.)          = {E_diel:16.6f}\n\n\n")
        f.write(f"  Total energy corrected (a.u. )    = {E_tot:16.6f}\n\n")
        f.write(f"  Dielectric energy corr. (a.u.)    = {E_diel:16.6f}\n\n\n")
        f.write(f"  Sum of polarization charges             = {sum_q:10.5f}\n\n")
        f.write(f"  Sum of polarization charges(corr.)      = {sum_q:10.5f}\n\n")
        f.write(f"  Total surface area of cavity (A**2)     = {A_tot:10.5f}\n\n")
        f.write(f"  Total volume of cavity (A**3)           = {V_tot:10.5f}\n\n\n")
        f.write("=====================================================\n\n\n")

        f.write("  Molecular car file : \n")
        f.write("generated_by_pyscf.cosmors\n\n")
        f.write("!BIOSYM archive 3\n")
        f.write("PBC=OFF\n\n")
        f.write("!DATE     Generated by PySCF\n")
        for lab, (x, y, z), el in zip(atom_labels, coords_A, elems):
            f.write(f"{lab:<8s}{x:12.6f}{y:12.6f}{z:12.6f} XXXX 1      xx      {el:1s}   0.000\n")
        f.write("end\n\nend\n\n")
        f.write("=====================================================\n\n\n")

        f.write("                         COSMO-RS Atomic data \n\n")
        f.write("  Atom number and name    Radius        Charge          Surface      Charge Density\n\n\n")
        for i, (lab, rA, q, aA2, sig) in enumerate(zip(atom_labels, rad_A, atom_charge, atom_area, atom_sigma), start=1):
            f.write(f"{i:9d}{lab:11s}{rA:11.2f}{q:14.5f}{aA2:14.5f}{sig:16.5f}\n")
        f.write("\n=====================================================\n\n\n")

        f.write("                               Segment information:\n\n")
        f.write(f"          total number of segments: {n_segments:5d}\n")
        f.write("          n             - segment number\n")
        f.write("          atom          - atom associated with segment n\n")
        f.write("          position      - segment coordinates\n")
        f.write("          charge        - segment charge\n")
        f.write("          area          - segment area  \n")
        f.write("          potential     - solute potential on a segment\n\n\n")
        f.write("  n   atom        position (X, Y, Z) [au]        charge      area      charge/area  potential\n\n")

        for n, a_idx, x_b, y_b, z_b, q, aA2, pot in zip(
                seg_idx, seg_atom, seg_x, seg_y, seg_z, seg_q, seg_area_A2, seg_pot):
            f.write(f"{n:4d}{a_idx:5d}"
                    f"{x_b:11.5f}{y_b:11.5f}{z_b:11.5f}"
                    f"{q:11.5f}{aA2:11.5f}{q/aA2:11.5f}{pot:11.5f}\n")

    return f_eps, n_segments, A_tot, V_tot, E_tot, E_diel, sum_q


def build_mol(record, basis="def2-SVP", verbose=3):
    """Build a PySCF Mole from a filtered JSONL record."""
    zs = record['atomic_numbers']
    xyz = record['coordinates']
    atoms = []
    for z, (x, y, z_) in zip(zs, xyz):
        sym = ELEM.get(int(z))
        if sym is None:
            raise ValueError(f"Unsupported element Z={z} in cid={record.get('cid')}")
        atoms.append((sym, (float(x), float(y), float(z_))))
    mol = gto.Mole()
    mol.unit = "Angstrom"
    mol.atom = atoms
    mol.charge = 0
    mol.spin = 0
    mol.basis = basis
    mol.verbose = verbose
    mol.build()
    return mol


def run_one(record, out_dir, basis="def2-SVP", xc="BP86", verbose=3):
    """Process a single record: SCF + COSMO -> .cosmo file. Returns timing dict."""
    cid = int(record['cid'])
    out_path = os.path.join(out_dir, f"{cid}.cosmo")
    timings = {'cid': cid, 'heavy_atom_count': record.get('heavy_atom_count'),
               'n_atoms': len(record['atomic_numbers']),
               'formula': record.get('formula'), 'smiles': record.get('smiles'),
               'output': out_path}
    t0 = time.time()
    try:
        mol = build_mol(record, basis=basis, verbose=verbose)
        timings['build_s'] = time.time() - t0

        t1 = time.time()
        mf = dft.RKS(mol)
        mf.xc = xc
        mf = solvent.PCM(mf)
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.eps = float("inf")
        e = mf.kernel()
        timings['scf_s'] = time.time() - t1
        timings['e_tot'] = float(e)
        timings['converged'] = bool(mf.converged)

        if not mf.converged:
            timings['status'] = 'scf_not_converged'
            return timings

        t2 = time.time()
        f_eps, n_seg, A_tot, V_tot, E_tot, E_diel, sum_q = write_dmol3_cosmo_file(out_path, mf)
        timings['write_s'] = time.time() - t2
        timings['f_eps'] = float(f_eps)
        timings['n_segments'] = int(n_seg)
        timings['area_A2'] = float(A_tot)
        timings['volume_A3'] = float(V_tot)
        timings['e_diel'] = float(E_diel)
        timings['sum_q'] = float(sum_q)
        timings['size_bytes'] = os.path.getsize(out_path)
        timings['status'] = 'ok'
    except Exception as exc:
        timings['status'] = 'error'
        timings['error'] = repr(exc)
        timings['traceback'] = traceback.format_exc()
    finally:
        timings['total_s'] = time.time() - t0
    return timings


def find_record(jsonl_path, cid=None, line_index=None, heavy=None, n=1):
    """Yield up to n matching records from JSONL."""
    found = 0
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            if cid is not None and int(rec['cid']) != int(cid):
                continue
            if line_index is not None and i != int(line_index):
                continue
            if heavy is not None and int(rec['heavy_atom_count']) != int(heavy):
                continue
            yield rec
            found += 1
            if found >= n: return


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jsonl', default='/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/data/filtered_500k.jsonl')
    p.add_argument('--cid', type=int, default=None, help='select record by CID')
    p.add_argument('--line-index', type=int, default=None, help='select Nth record (0-based)')
    p.add_argument('--heavy', type=int, default=None, help='select first record with this heavy-atom-count')
    p.add_argument('--out-dir', default='/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/cosmo_outputs')
    p.add_argument('--basis', default='def2-SVP')
    p.add_argument('--xc', default='BP86')
    p.add_argument('--verbose', type=int, default=3, help='PySCF verbosity (3=normal, 0=silent)')
    p.add_argument('--n', type=int, default=1, help='number of records to process')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[config] jsonl={args.jsonl}  out_dir={args.out_dir}")
    print(f"[config] xc={args.xc}  basis={args.basis}  pcm=COSMO  eps=inf  no-geom-opt")

    n_done = 0
    for rec in find_record(args.jsonl, cid=args.cid, line_index=args.line_index,
                           heavy=args.heavy, n=args.n):
        print(f"\n[mol] cid={rec['cid']}  heavy={rec['heavy_atom_count']}  "
              f"natoms={len(rec['atomic_numbers'])}  formula={rec.get('formula')}")
        t = run_one(rec, args.out_dir, basis=args.basis, xc=args.xc, verbose=args.verbose)
        print(f"[result] status={t['status']}  total={t['total_s']:.1f}s  "
              f"scf={t.get('scf_s', float('nan')):.1f}s  converged={t.get('converged')}")
        if t['status'] == 'ok':
            print(f"[result] segments={t['n_segments']}  area={t['area_A2']:.2f}A^2  "
                  f"sum_q={t['sum_q']:+.4f}e  out={t['output']} ({t['size_bytes']/1024:.1f} KB)")
        else:
            print(f"[result] error: {t.get('error')}")
        n_done += 1
        # Append timing record to log
        log_path = os.path.join('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs', 'pilot_timings.jsonl')
        with open(log_path, 'a') as lf:
            lf.write(json.dumps(t) + '\n')

    if n_done == 0:
        print("[warn] no matching records found", file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
