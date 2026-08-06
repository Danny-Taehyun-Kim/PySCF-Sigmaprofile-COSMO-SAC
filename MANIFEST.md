# Repository Contents

## src/generation/ — σ-profile generation pipeline (11 files)
- `filter_to_jsonl.py` — PubChemQC subset filtering
- `pubchemqc_to_cosmo_bp86.py` — PySCF BP86/def2-SVP COSMO driver
- `process_chunk.py` — SLURM array chunk runner
- `extract_all_sigmas.py` — .cosmo → .sigma converter (Hsieh averaging)
- `smiles_to_sigma.py` — single-molecule SMILES → .cosmo → .sigma for compounds absent
  from PubChemQC (RDKit ETKDG + MOPAC PM6 geometry, same COSMO settings as the database)
- `fix_sigma_nan.py` — patch for occasional Hsieh-averaging NaNs
- `build_master_index.py` — metadata index assembler
- `update_master_index.py` — incremental index updates after chunk reruns
- `cas_to_cid.py` — CAS Registry → PubChem CID lookup (REST)
- `validate_density_fitting.py` — DF speed/accuracy sanity-check vs no-DF
- `build_public_sigma_index.py` — converts master_index → public 11-column index

## src/refit/ — sequential reparametrization (Hsieh 3-profile, 5 files)
- `prepare_training_data.py` — split into no-HB / HB-OH / HB-OT subsets
- `stage1_AES_BES.py` — stage 1 (electrostatic A_ES, B_ES)
- `stage2_cOH.py` — stage 2 (c_OH_OH)
- `stage3_cOT.py` — stage 3 (c_OH_OT, c_OT_OT)
- `test_evaluation_sequential.py` — held-out test set RMSE/MAE

## src/validation/ — three-property validation (8 files)
- `compare_vs_bell_reference.py` — σ-profile vs Bell 2020 UD DMol3 reference
- `section_4_3_gamma_inf.py` — γ∞ validation on NIST overlap
- `section_4_4_vle.py` + `vle_data_prep.py` + `vle_bubble_point.py` — VLE
- `section_4_5_sle.py` + `sle_data_prep.py` + `sle_solubility_calc.py` — SLE

## src/slurm/ — SLURM batch drivers (6 files)
- `run_cosmo_array.sh` — main 360k-molecule production array
- `submit_pilot.sh` / `run_mini_pilot.sh` — pilot tests
- `run_sanity.sh` / `run_sanity_resume.sh` — small sanity runs
- `run_extract_sigma.sh` — σ-profile extraction batch

## data/ — small public artefacts (59 MB)
- `sequential_final_params.json` — refitted 5 parameters
   (A_ES, B_ES, c_OH_OH, c_OH_OT, c_OT_OT) + Hsieh defaults + per-stage RMSE
- `sigma_profile_index.parquet` — full 361,583-molecule index, 11 columns (19 MB)
- `sigma_profile_index.csv` — same content, human-readable CSV (42 MB)
   Columns: CID, Chemical_Formula, CAS, Chemical_Family, Molecular_Weight,
   Heavy_Atoms, Vcosmo_A3, Acosmo_A2, COSMO_Segments, SMILES, InChIKey
- `LICENSE` — CC-BY-4.0 License for data artefacts, Copyright 2026 Tae Hyun Kim

## examples/ — 10 well-known small molecules (162 KB)
- `sample_sigma/<CID>.sigma` — water, methanol, ethanol, acetone, benzene,
   n-hexane, acetic acid, ethylene glycol, chloroform, acetonitrile
- `sample_index.csv` — corresponding metadata (with `common_name` column)

## Top-level
- `README.md` — database overview, validation summary, quick-start guide (~196 lines)
- `DATA_DICT.md` — detailed data dictionary, σ-profile format, index columns,
   refit parameters, data-quality stats (~215 lines)
- `MANIFEST.md` — this file, repository contents listing
- `LICENSE` — MIT License, Copyright 2026 Tae Hyun Kim (covers source code)
- `requirements.txt` — Python deps (numpy, scipy, pandas, pyarrow, rdkit,
   pyscf, ijson, matplotlib; cCOSMO via NIST repo)

## NOT INCLUDED (deliberately)
- **Full σ-profile dataset** (361,583 files, 5.6 GB) → Zenodo deposit
  (DOI 10.5281/zenodo.20672192, https://doi.org/10.5281/zenodo.20672192)
- **Raw .cosmo files** (102 GB) → regenerable via `pubchemqc_to_cosmo_bp86.py`
- **PubChemQC input** (`filtered_500k.jsonl`, 643 MB) → Zenodo bundle
- **Paper figure scripts** (`section_4_1_*`, `section_4_2_*`, `section_4_4_parity_overlay.py`,
  `section_4_5_22_panels.py`, etc.) — kept in author's source tree, not needed for users
  reproducing the data; available on request.
- **Iterative SLE solver versions** (`sle_solubility_v2/v3/v4_brent.py`) — only the final
  `sle_solubility_calc.py` is shipped.
- **`run_with_klamt.py`** — alternate-radii experimental driver. Its only public
  consumer (`validate_density_fitting.py`) now inlines the `KLAMT_BOHR` construction,
  so this file is no longer required to use the repository.
