#!/usr/bin/env python
"""Build the public sigma_profile_index (VT-2005 style) for Scientific Data
deposit.

Filter: sigma_status == 'ok' (361,583 expected).
Generates InChIKey from SMILES via RDKit in parallel.
Output: public_release/sigma_profile_index.{csv,parquet}
"""
import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")  # quiet RDKit warnings

MASTER = "/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/refit_data/master_index.parquet"
OUT_DIR = Path("/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/public_release")


def smi_to_inchikey(smi):
    if not isinstance(smi, str) or not smi:
        return ""
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return ""
        return Chem.MolToInchiKey(m)
    except Exception:
        return ""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading master_index ...")
    df = pd.read_parquet(MASTER)
    print(f"      shape: {df.shape}")
    print(f"      sigma_status: {df['sigma_status'].value_counts().to_dict()}")

    keep = df[df["sigma_status"] == "ok"].copy()
    print(f"\n[2/4] Filtered to sigma_status=='ok': {len(keep):,} rows")

    print("\n[3/4] Generating InChIKey from SMILES (parallel, 8 workers) ...")
    smiles_list = keep["smiles"].tolist()
    with Pool(8) as pool:
        inchikeys = pool.map(smi_to_inchikey, smiles_list, chunksize=2000)
    keep["inchikey"] = inchikeys
    n_ok = sum(1 for k in inchikeys if k)
    print(f"      InChIKey generated: {n_ok:,}/{len(inchikeys):,} "
          f"({100*n_ok/len(inchikeys):.2f}%)")

    print("\n[4/4] Assembling public columns ...")
    public = pd.DataFrame({
        "CID":              keep["cid"].astype(int),
        "Chemical_Formula": keep["molecular_formula"].astype(str),
        "CAS":              keep["cas_rn"].fillna("").astype(str).replace("nan", ""),
        "Chemical_Family":  keep["chemical_family"].replace("invalid", ""),
        "Molecular_Weight": keep["molecular_mass"].round(5),
        "Heavy_Atoms":      keep["heavy_atom_count"].astype(int),
        "Vcosmo_A3":        keep["cavity_volume_A3"].round(3),
        "Acosmo_A2":        keep["cavity_area_A2"].round(3),
        "COSMO_Segments":   keep["n_segments"].astype("Int64"),
        "SMILES":           keep["smiles"].astype(str),
        "InChIKey":         keep["inchikey"],
    })
    public = public.sort_values("CID").reset_index(drop=True)

    csv_path = OUT_DIR / "sigma_profile_index.csv"
    pq_path = OUT_DIR / "sigma_profile_index.parquet"
    public.to_csv(csv_path, index=False)
    public.to_parquet(pq_path, index=False)
    print(f"  wrote {csv_path}  ({csv_path.stat().st_size/1e6:.1f} MB)")
    print(f"  wrote {pq_path}  ({pq_path.stat().st_size/1e6:.1f} MB)")

    # ---- summary ----
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total rows:                  {len(public):,}  (expected 361,583)")
    print()
    print(f"Missing values:")
    nempty_cas = (public["CAS"] == "").sum()
    nempty_ik = (public["InChIKey"] == "").sum()
    nempty_fam = (public["Chemical_Family"] == "").sum()
    print(f"  CAS empty:               {nempty_cas:>7,}  "
          f"({100*nempty_cas/len(public):.2f}%)")
    print(f"  InChIKey empty:          {nempty_ik:>7,}  "
          f"({100*nempty_ik/len(public):.2f}%)")
    print(f"  Chemical_Family empty:   {nempty_fam:>7,}  "
          f"({100*nempty_fam/len(public):.2f}%)  "
          f"[was 'invalid' in master_index]")
    print()
    print(f"Molecular_Weight range:      "
          f"{public['Molecular_Weight'].min():.3f}  –  "
          f"{public['Molecular_Weight'].max():.3f}")
    print(f"Heavy_Atoms range:           "
          f"{public['Heavy_Atoms'].min()} – {public['Heavy_Atoms'].max()}")
    print(f"Vcosmo_A3 range:             "
          f"{public['Vcosmo_A3'].min():.2f} – {public['Vcosmo_A3'].max():.2f}")
    print(f"Acosmo_A2 range:             "
          f"{public['Acosmo_A2'].min():.2f} – {public['Acosmo_A2'].max():.2f}")
    print(f"COSMO_Segments range:        "
          f"{public['COSMO_Segments'].min()} – {public['COSMO_Segments'].max()}")
    print()
    print("Chemical_Family value counts (non-empty, top 20):")
    fc = public[public["Chemical_Family"] != ""]["Chemical_Family"].value_counts()
    print(fc.head(20).to_string())
    print()
    print("Sample 12 rows (VT-style):")
    print(public.head(12).to_string())


if __name__ == "__main__":
    main()
