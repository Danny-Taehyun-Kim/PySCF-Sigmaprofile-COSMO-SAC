# Data Dictionary

This document describes the file formats and column meanings for the public σ-profile
dataset associated with this repository. Use it together with `MANIFEST.md` (which
lists what is in the repository) to interpret the data.

## 1. Dataset overview

The deposit contains 361,583 σ-profiles for organic molecules, computed with PySCF
BP86/def2-SVP under the conductor-screening limit (COSMO, ε=∞). Geometries are taken
from PubChemQC (PM6 pre-optimized) without further reoptimization. σ-profiles follow
the 3-profile Hsieh-2010 convention (NHB, OH, OT sub-profiles) with σ_hb = 0.0084 e/Å²
and f_decay = 3.57.

The intended use is COSMO-SAC fluid-phase property prediction (γ∞, VLE, SLE, vapor
pressure) and as training data for machine-learning models of σ-profiles. The
repository also ships a sequential reparametrization of the five Hsieh-2010
interaction constants fitted on the γ∞ subset of NIST ThermoData Engine.

## 2. File listing

| File | Format | Description |
|------|--------|-------------|
| `<CID>.sigma` (361,583 files) | text, 3-line header + 153 data rows | per-molecule σ-profile |
| `data/sigma_profile_index.csv` | CSV | 361,583 rows by 11 columns, indexes all .sigma files |
| `data/sigma_profile_index.parquet` | Apache Parquet | same content as CSV, smaller and typed |
| `data/sequential_final_params.json` | JSON | refitted Hsieh interaction constants plus baselines and stage RMSE |
| `filtered_500k.jsonl` (separate Zenodo bundle) | JSON Lines, 643 MB | PubChemQC input subset used to drive the COSMO calculations |

The full set of 361,583 `.sigma` files (about 5.6 GB uncompressed) is archived on
Zenodo. The GitHub repository ships 10 representative files in `examples/sample_sigma/`.
Every `.sigma` file name is `<CID>.sigma` where `<CID>` is the PubChem Compound
Identifier, and the same `CID` appears in the `CID` column of
`sigma_profile_index.csv`. The index and the .sigma files are joined on this column.

## 3. Format of the .sigma files

### Header (3 lines, all starting with `#`)

```
# meta: {"name": "?", "CAS": "?", "area [A^2]": 42.73108, "volume [A^3]": 24.99613, "r_av [A]": 1.5191269449366247, "f_decay": 3.57, "sigma_hb [e/A^2]": 0.0084, "averaging": "Hsieh", "disp. flag": "H2O", "disp. e/kB [K]": 70.75953333333332}
# Rows are given as: sigma [e/A^2] followed by a space, then psigmaA [A^2]
# In the case of three sigma profiles, the order is NHB, OH, then OT
```

The first line carries a JSON object with COSMO cavity metadata and the COSMO-SAC
averaging parameters. The fields are described below.

| Field | Units | Description |
|-------|-------|-------------|
| `name` | text | placeholder, always `"?"`, kept for DMol3 format compatibility (do not parse, use the index instead) |
| `CAS` | text | placeholder, always `"?"`, kept for DMol3 format compatibility (do not parse, use the index instead) |
| `area [A^2]` | Å² | COSMO cavity surface area |
| `volume [A^3]` | Å³ | COSMO cavity volume |
| `r_av [A]` | Å | Hsieh averaging radius applied to the segment charges |
| `f_decay` | dimensionless | Hsieh decay factor (3.57 for every file in this dataset) |
| `sigma_hb [e/A^2]` | e/Å² | hydrogen-bond cutoff (0.0084 for every file) |
| `averaging` | text | always `"Hsieh"` |
| `disp. flag` | text | dispersion class used by COSMO-SAC (e.g. `H2O`, `HB-DONOR-ACCEPTOR`, `HB-ACCEPTOR`, `NHB`) |
| `disp. e/kB [K]` | K | dispersion parameter ε/k_B, can be `null` for molecules without a tabulated value |

The second and third lines document the row format and sub-profile ordering. Parsers
should skip any line starting with `#`.

### Data rows (153 lines)

After the 3 header lines, the file holds exactly 153 data lines. Each line has two
white-space-separated columns.

| Column | Units | Description |
|--------|-------|-------------|
| `sigma` | e/Å² | screening-charge density |
| `psigmaA` | Å² | surface area carrying that σ value, sometimes written p(σ)·A |

The 153 rows are organized as 3 sub-profiles of 51 rows each. The σ value resets at
each sub-profile boundary, so σ is written explicitly on every row (never implicit
from grid position).

| Sub-profile | Line range (1-indexed, after header) | Meaning |
|-------------|---------------------------------------|---------|
| NHB | rows 4 to 54 of the file | non-hydrogen-bonding surface |
| OH | rows 55 to 105 | hydroxyl-type hydrogen-bonding surface |
| OT | rows 106 to 156 | other hydrogen-bonding surface (NH, COOH, etc.) |

The σ grid is identical for every sub-profile and every molecule.

| Quantity | Value |
|----------|-------|
| σ range | −0.025 to +0.025 e/Å² |
| Bin spacing | 0.001 e/Å² |
| Number of bins | 51 |
| Total data rows per file | 153 (3 sub-profiles × 51 bins) |

The total σ-profile that COSMO-SAC consumes is the sum of the three sub-profiles
at each σ bin, namely `p_total(σ) = p_NHB(σ) + p_OH(σ) + p_OT(σ)`.

## 4. Columns of sigma_profile_index.csv

The index has 361,583 rows and 11 columns. Every row corresponds to one `.sigma`
file. The same content is in `sigma_profile_index.parquet` with native types.

| Column | Type | Units | Description |
|--------|------|-------|-------------|
| `CID` | int64 | none | PubChem Compound Identifier, also the .sigma file name |
| `Chemical_Formula` | string | none | molecular formula (Hill notation) |
| `CAS` | string | none | CAS Registry Number, empty when PubChem has no CAS for this CID |
| `Chemical_Family` | string | none | dominant functional-group class (see notes below), empty for 5,315 records |
| `Molecular_Weight` | float64 | g/mol | average molecular weight (natural isotope abundances) rounded to 5 decimals |
| `Heavy_Atoms` | int64 | count | non-hydrogen atom count |
| `Vcosmo_A3` | float64 | Å³ | COSMO cavity volume, same value as `volume` in the .sigma header |
| `Acosmo_A2` | float64 | Å² | COSMO cavity surface area, same value as `area` in the .sigma header |
| `COSMO_Segments` | int64 | count | number of cavity surface segments generated by PySCF |
| `SMILES` | string | none | input SMILES taken from PubChemQC |
| `InChIKey` | string | none | InChIKey generated from `SMILES` by RDKit, empty for 5,315 records where the SMILES cannot be parsed |

The `Chemical_Family` column uses the classification produced by the index builder
(`src/generation/build_master_index.py`). A bare label like `alcohol` or `aromatic`
means the molecule contains only that functional class. A label with a trailing `+`
(for example `alcohol+`, `aromatic+`) means the molecule contains that class together
with at least one other group, so it is hetero-functional. The most common categories
in the dataset are `amide+` (79,655 records), `carboxylic_acid+` (31,352),
`ester+` (29,271), `alcohol+` (26,034), `amine+` (24,798) and `aromatic` (24,590).

## 5. Linking σ-profiles to metadata

The `.sigma` file name is the PubChem CID, and the index uses the same identifier
in its `CID` column. Look up properties for a profile by reading the index and
filtering on `CID`. The placeholder fields in the .sigma header (`name`, `CAS`) are
not authoritative and should not be parsed for chemistry; use the index instead.

Python example.

```python
import pandas as pd
import numpy as np

index = pd.read_parquet("data/sigma_profile_index.parquet")

cid = 962                            # water
meta = index[index["CID"] == cid].iloc[0]
print(meta["Chemical_Formula"], meta["SMILES"], meta["Vcosmo_A3"])

sigma_path = f"<sigma_dir>/{cid}.sigma"
rows = []
with open(sigma_path) as fh:
    for line in fh:
        if line.startswith("#") or not line.strip():
            continue
        s, p = line.split()
        rows.append((float(s), float(p)))

assert len(rows) == 153
arr = np.asarray(rows).reshape(3, 51, 2)   # (sub-profile, bin, [sigma, p])
nhb, oh, ot = arr[0, :, 1], arr[1, :, 1], arr[2, :, 1]
p_total = nhb + oh + ot
```

## 6. Data-quality notes

Counts in this section were measured directly on `sigma_profile_index.csv`.

| Item | Count | Share | Comment |
|------|------:|------:|---------|
| Total records | 361,583 | 100% | every record has a valid `.sigma` file |
| `CAS` empty | 352,856 | 97.59% | most PubChem CIDs do not carry a CAS Registry Number |
| `InChIKey` empty | 5,315 | 1.47% | RDKit rejects the SMILES (typically non-standard valence like `[NH2]+` or `=[N]=`) |
| `Chemical_Family` empty | 5,315 | 1.47% | exactly the same records as the InChIKey failures, both fail because the SMILES cannot be parsed |
| `Heavy_Atoms == 0` | 5 | 0.001% | five PubChem CIDs for molecular hydrogen H₂ (identical structure under different CIDs) |

The 5,315 records with empty `InChIKey` and `Chemical_Family` still have valid
`.sigma` files, since PySCF accepted the SMILES even when RDKit did not.

Value ranges across the dataset.

| Field | Min | Max |
|-------|----:|----:|
| `Molecular_Weight` (g/mol) | 2.01588 | 249.99584 |
| `Heavy_Atoms` | 0 | 19 |
| `Vcosmo_A3` (Å³) | 13.105 | 352.685 |
| `Acosmo_A2` (Å²) | 27.469 | 398.089 |
| `COSMO_Segments` | 434 | 6,613 |

The upper Molecular_Weight bound of about 250 g/mol comes from the filter applied
to the PubChemQC input subset (`scripts/filter_to_jsonl.py`). The five H₂ entries
are an artefact of multiple PubChem CIDs pointing at the same simple structure and
can be excluded for COSMO-SAC use (a single-atom cavity gives a degenerate σ-profile).

## 7. Refitted COSMO-SAC parameters

The file `data/sequential_final_params.json` contains five interaction constants
obtained by a 3-stage sequential nonlinear least-squares fit (soft_l1 loss) of γ∞
on a subset of NIST ThermoData Engine.

| Parameter | Refit value | Hsieh-2010 default | Refit / default | Units |
|-----------|------------:|-------------------:|----------------:|-------|
| `A_ES` | 5,798.855 | 6,525.69 | 0.889 | kcal·Å⁴ / (mol·e²) |
| `B_ES` | 3.611 × 10⁸ | 1.486 × 10⁸ | 2.430 | kcal·Å⁴·K² / (mol·e²) |
| `c_OH_OH` | 2,449.877 | 4,013.78 | 0.610 | kcal·Å⁴ / (mol·e²) |
| `c_OH_OT` | 1,834.940 | 3,016.43 | 0.608 | kcal·Å⁴ / (mol·e²) |
| `c_OT_OT` | 1,347.901 | 932.31 | 1.446 | kcal·Å⁴ / (mol·e²) |

The fit used 24,522 training records (3,261 no-HB, 18,118 HB-OH, 3,143 HB-OT,
random split with seed 42). Per-stage RMSE of `ln γ∞` improved as follows.

| Stage | Subset | Baseline RMSE | Refit RMSE |
|-------|--------|--------------:|-----------:|
| 1 | no HB | 0.327 | 0.306 |
| 2 | HB-OH | 0.934 | 0.922 |
| 3 | HB-OT | 0.706 | 0.690 |

These values replace the Hsieh-2010 defaults when COSMO-SAC is evaluated on
σ-profiles produced by the present pipeline (PySCF BP86/def2-SVP + COSMO ε=∞ with
Klamt cavity at `vdw_scale=1.0`). They are not transferable to σ-profiles from
DMol3 or other generators without re-evaluation, because the absolute σ-profile
mass and cavity volume differ by a few percent between generators.
