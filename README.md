# PubChemQC COSMO sigma-profile database

A collection of 361,583 COSMO σ-profiles for organic molecules drawn from
PubChemQC, computed with PySCF and intended for COSMO-SAC calculations and
machine-learning applications in fluid-phase thermodynamics.

## Overview

The dataset covers 361,583 organic molecules with molecular weight up to
about 250 g/mol. σ-profiles were obtained by single-point PySCF BP86/def2-SVP
calculations under the conductor-screening limit (COSMO, ε=∞) on PM6
geometries taken from PubChemQC, without further geometry reoptimization.
Each profile follows the 3-sub-profile (NHB, OH, OT) Hsieh-2010 convention
with σ_hb = 0.0084 e/Å² and f_decay = 3.57. The repository also ships a
sequential reparametrization of the five Hsieh COSMO-SAC interaction
constants fitted on a γ∞ subset of the NIST ThermoData Engine.

Intended uses are COSMO-SAC prediction of activity coefficients, VLE, and
SLE behavior, and training data for machine-learning models of σ-profiles
or fluid-phase properties.

At 361,583 molecules, this is the largest open-source σ-profile database
released to date, approximately 162× larger than the NIST cCOSMO σ-profile
database of Bell et al. (2020), 6.8× larger than the CHAOS database, and
206× larger than the LVPP database.

## Repository contents

This GitHub repository holds the pipeline code, the molecule index, refit
parameters, and a small set of example profiles. The full σ-profile dataset
lives on a separate Zenodo deposit.

**GitHub (this repo)**

| Path | Contents |
|------|----------|
| `src/generation/` | PubChemQC filtering, PySCF COSMO driver, .sigma extraction |
| `src/refit/` | 3-stage sequential reparametrization scripts |
| `src/validation/` | γ∞, VLE, SLE benchmarks against NIST data |
| `src/slurm/` | SLURM batch drivers used to run the pipeline |
| `data/sigma_profile_index.csv` | molecule index, 361,583 rows by 11 columns (42 MB) |
| `data/sigma_profile_index.parquet` | same index as Parquet (19 MB) |
| `data/sequential_final_params.json` | refitted COSMO-SAC parameters |
| `examples/sample_sigma/` | 10 sample `.sigma` files for well-known small molecules |
| `examples/sample_index.csv` | metadata for the 10 samples |
| `DATA_DICT.md`, `MANIFEST.md` | format specification and file listing |

**Zenodo (DOI 10.5281/zenodo.20672192)**

| Item | Size |
|------|-----:|
| 361,583 `.sigma` files | 5.6 GB uncompressed |
| `sigma_profile_index.parquet` (same as GitHub) | 19 MB |
| `sequential_final_params.json` | 1 KB |
| `filtered_500k.jsonl` (PubChemQC subset used as SCF input) | 643 MB |

## Quick start

### Install

```bash
pip install -r requirements.txt
# cCOSMO (Bell et al. 2020), install from https://github.com/usnistgov/COSMOSAC
```

### Browse the molecule index

```python
import pandas as pd

index = pd.read_parquet("data/sigma_profile_index.parquet")
print(index.shape)         # (361583, 11)
print(index.columns.tolist())
# ['CID', 'Chemical_Formula', 'CAS', 'Chemical_Family',
#  'Molecular_Weight', 'Heavy_Atoms', 'Vcosmo_A3', 'Acosmo_A2',
#  'COSMO_Segments', 'SMILES', 'InChIKey']

# Filter to carboxylic acids (pure or hetero-functional)
acids = index[index["Chemical_Family"].str.startswith("carboxylic_acid", na=False)]
print(len(acids), "carboxylic-acid-containing molecules")
```

### Read a σ-profile

```python
import numpy as np

def read_sigma(path):
    """Parse a .sigma file. Returns (sigma_grid, nhb, oh, ot) all length 51."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            s, p = line.split()
            rows.append((float(s), float(p)))
    arr = np.asarray(rows).reshape(3, 51, 2)
    sigma = arr[0, :, 0]                            # σ grid (same for every sub-profile)
    nhb, oh, ot = arr[0, :, 1], arr[1, :, 1], arr[2, :, 1]
    return sigma, nhb, oh, ot

sigma, nhb, oh, ot = read_sigma("examples/sample_sigma/962.sigma")   # water
p_total = nhb + oh + ot
```

### Generate a σ-profile for a new molecule

Molecules that are not in PubChemQC can be added with
`src/generation/smiles_to_sigma.py`, which runs the whole pipeline for a single SMILES:

```bash
export COSMOSAC_PROFILES_DIR=/path/to/COSMOSAC/profiles   # Bell et al. to_sigma.py

python src/generation/smiles_to_sigma.py "CCO" --name ethanol --outdir ./out
# [1/4] RDKit ETKDGv3 + UFF          9 atoms
# [2/4] MOPAC PM6 optimisation
# [3/4] PySCF COSMO single point    1276 segments
# [4/4] Hsieh sigma extraction       156 lines
#         sub-profile areas: NHB   75.534  OH  14.297  OT   0.000  total   89.831 A^2
```

Both the `.cosmo` and the `.sigma` file are written; pass `--no-keep-cosmo` to discard the
intermediate `.cosmo`. Other options: `--geom {pm6,uff,none}`, `--basis`, `--xc`, `--no-df`,
`--cosmosac-dir`, `--mopac`. Requires MOPAC for the default `--geom pm6`
(`conda install -c conda-forge mopac`); see `requirements.txt`.

The quantum-chemistry and averaging settings are identical to those used for every
profile in the database — BP86/def2-SVP, COSMO with ε = ∞, Klamt radii with
`vdw_scale = 1.0`, density fitting, and Hsieh three-profile averaging — so the resulting
`.sigma` file is interchangeable with the published ones.

> ⚠️ **Geometry differs in origin.** Database entries use the PM6 geometry supplied by
> PubChemQC; a new molecule is built here with RDKit ETKDGv3 + UFF and then optimised with
> MOPAC PM6. The level of theory is the same, but the two PM6 minimisations are
> independent, so a molecule present in both will not reproduce bit-for-bit.
>
> ⚠️ **Use the refitted parameters.** Profiles generated with this pipeline must be used
> with the parameters in [`data/sequential_final_params.json`](data/sequential_final_params.json),
> not the Hsieh-2010 defaults — see [Refitted COSMO-SAC parameters](#refitted-cosmo-sac-parameters).

Only neutral closed-shell molecules composed of H, C, N, O, F, P, S and Cl are supported,
matching the scope of the database and of the Klamt radii table.

**Self-check.** Three molecules that are also in the database:

| Molecule | SMILES | Cavity area (Å²) | σ-profile RMSE vs database (Å²) |
|---|---|---|---|
| ethanol | `CCO` | 89.83 | 0.065 |
| water | `O` | 42.79 | 0.112 |
| acetone | `CC(=O)C` | 104.14 | 0.076 |

These values were obtained with `--geom pm6` and compared against the corresponding entries
in `examples/sample_sigma/`. The agreement is well within the difference between PySCF and
DMol3 σ-profiles reported in the paper (median 1.37 Å²), even though the geometry is
re-optimized independently rather than taken from PubChemQC.

## Full dataset

The complete 361,583 `.sigma` files (about 5.6 GB) are archived on Zenodo
(DOI 10.5281/zenodo.20672192). After download, every file is named
`<CID>.sigma` where `<CID>` is the PubChem Compound Identifier, and the
same CID appears in the `CID` column of `data/sigma_profile_index.parquet`.

## Downloading the full dataset

The complete σ-profile database is openly available on Zenodo:

**DOI: [10.5281/zenodo.20672192](https://doi.org/10.5281/zenodo.20672192)**

Files on Zenodo (462 MB total):

| File | Size | Description |
|------|------|-------------|
| `sigma_profiles_main_raw.tar.gz` | 255 MB | 361,583 individual `.sigma` files in a tarball |
| `sigma_profiles_main.parquet` | 117 MB | Analysis-ready parquet (one row per molecule, p_000..p_152) |
| `sigma_profile_index.csv` | 40 MB | Molecule-level metadata (excluded from this repo) |
| `sigma_profile_index.parquet` | 19 MB | Same metadata in parquet (excluded from this repo) |
| `sequential_final_params.json` | 1.2 KB | Recalibrated COSMO-SAC parameters (also in `data/`) |

Download:

```bash
# Analysis-ready parquet (recommended)
wget https://zenodo.org/records/20672192/files/sigma_profiles_main.parquet
wget https://zenodo.org/records/20672192/files/sigma_profile_index.parquet

# Raw .sigma files (alternative)
wget https://zenodo.org/records/20672192/files/sigma_profiles_main_raw.tar.gz
tar -xzf sigma_profiles_main_raw.tar.gz
```

Note: `data/sigma_profile_index.csv` and `data/sigma_profile_index.parquet`
are excluded from this repo via `.gitignore`. The identical files are part
of the Zenodo deposit.

## Refitted COSMO-SAC parameters

`data/sequential_final_params.json` contains five exchange-energy parameters
recalibrated on the γ∞ benchmark with the σ-profiles in this dataset. They
replace the Hsieh-2010 defaults when COSMO-SAC is evaluated on these
PySCF-derived profiles.

| Parameter | Refit value | Hsieh-2010 default |
|-----------|------------:|-------------------:|
| `A_ES` | 5,798.855 | 6,525.69 |
| `B_ES` | 3.611 × 10⁸ | 1.486 × 10⁸ |
| `c_OH_OH` | 2,449.877 | 4,013.78 |
| `c_OH_OT` | 1,834.940 | 3,016.43 |
| `c_OT_OT` | 1,347.901 | 932.31 |

Units are `kcal·Å⁴ / (mol·e²)` for the c-coefficients and `A_ES`, with `B_ES`
carrying an additional factor of K² from the temperature scaling
`c_ES(T) = A_ES + B_ES / T²`. The fit used 24,522 NIST γ∞ records split
into no-HB, HB-OH, and HB-OT subsets. See `DATA_DICT.md` Section 7 for the
per-stage RMSE and training-data breakdown.

## Validation summary

The refitted parameters were validated against three experimental benchmarks
from the NIST/TRC ThermoData Engine.

| Property | Test set | RMSE (this work) | RMSE (Hsieh default) |
|----------|----------|-----------------:|---------------------:|
| γ∞ (ln scale) | 9,748 records, 1,559 binary pairs | 0.898 | 0.961 |
| VLE (mean P deviation) | 12 binary systems | 3.12% | 3.92% |
| SLE (log₁₀ x_sat RMSE) | 22 (solute, solvent) pairs | 0.412 | 0.458 |

The open-source pipeline matches or slightly exceeds the established
DMol3-based reference (Hsieh defaults applied to the DMol3 σ-profiles of
Bell et al.) for all three properties. See the paper for the full validation
methodology and per-class breakdowns.

## Reproducing the pipeline

The three stages of the pipeline are organized under `src/`.

| Folder | Purpose |
|--------|---------|
| `src/generation/` | filter PubChemQC, run PySCF BP86/def2-SVP COSMO, extract Hsieh-averaged σ-profiles, build the metadata index, and generate profiles for new molecules from SMILES |
| `src/refit/` | 3-stage sequential nonlinear least-squares fit of the five Hsieh parameters |
| `src/validation/` | independent evaluation on γ∞, VLE bubble points, and SLE solubility curves drawn from NIST data |

The SLURM batch scripts in `src/slurm/` show how the production run was
launched on an HPC cluster. See `MANIFEST.md` for the per-file listing.

## Data format

Each `.sigma` file has a 3-line comment header followed by 153 data rows
(3 sub-profiles × 51 σ-bins on the grid −0.025 to +0.025 e/Å² with
0.001 e/Å² spacing). The σ value is written explicitly on every row and
resets at each sub-profile boundary. The full format specification, with
the meaning of every header field and index column, is in `DATA_DICT.md`.

## Citation

If you use this dataset, please cite both the paper and the Zenodo deposit.

- Paper citation: TBD
- Zenodo dataset DOI: 10.5281/zenodo.20672192

## License

- Code (`src/`, scripts) is released under the **MIT License**, see `LICENSE`.
- Data (`data/`, the example σ-profiles in `examples/`, and the full Zenodo
  bundle) is released under **Creative Commons Attribution 4.0 International
  (CC-BY-4.0)**, see `data/LICENSE`.

Attribution requires citing the paper and the Zenodo deposit listed in the
**Citation** section above.

## References

- PubChemQC. Nakata, M.; Shimazaki, T. *J. Chem. Inf. Model.* **2017**, 57, 1300.
- cCOSMO parser and COSMO-SAC implementation. Bell, I. H.; et al.
  *J. Chem. Theory Comput.* **2020**, 16, 2635.
- PySCF. Sun, Q.; et al. *WIREs Comput. Mol. Sci.* **2018**, 8, e1340.
- COSMO-SAC theory. Lin, S.-T.; Sandler, S. I. *Ind. Eng. Chem. Res.* **2002**,
  41, 899. Hsieh, C.-M.; Sandler, S. I.; Lin, S.-T. *Fluid Phase Equilib.*
  **2010**, 297, 90.
