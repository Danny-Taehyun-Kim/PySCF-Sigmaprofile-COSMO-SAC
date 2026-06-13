"""Patch in-place: replace ' NaN}' with ' null}' in sigma file meta JSON.

Bell's to_sigma.py writes Python float NaN literally as 'NaN' which is not
valid JSON. nlohmann::json (used by cCOSMO) refuses to parse. Convert to
null, which cCOSMO handles (treats disp.e as default/zero).

Only rewrites the metadata header line; sigma data is untouched.
"""
import os, time
from pathlib import Path

SIGMA_DIR = Path('/fs/scratch/PAS3236/t3hot/sigma_profiles/main')
files = sorted(SIGMA_DIR.iterdir())


if __name__ == "__main__":
    print(f"Scanning {len(files):,} files ...")

    t0 = time.time()
    n_nan = 0
    n_ok = 0
    n_err = 0

    for i, f in enumerate(files):
        if not f.name.endswith('.sigma'): continue
        try:
            with open(f, 'r+') as fp:
                # Read just the first line (small)
                line1 = fp.readline()
                if 'NaN' not in line1:
                    n_ok += 1
                    continue
                # Read the rest
                rest = fp.read()
                new_line1 = line1.replace(': NaN,', ': null,').replace(': NaN}', ': null}')
                # Re-write the whole file (small ~5 KB)
                fp.seek(0)
                fp.write(new_line1)
                fp.write(rest)
                fp.truncate()
                n_nan += 1
        except Exception as e:
            n_err += 1
            if n_err <= 5:
                print(f"  err {f.name}: {e}")
        if (i + 1) % 50000 == 0:
            el = time.time() - t0
            print(f"  [{i+1:>7,}/{len(files):,}] patched={n_nan:,} clean={n_ok:,} err={n_err}  ({el:.0f}s)")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s")
    print(f"  patched (NaN→null): {n_nan:,}")
    print(f"  clean (no NaN):     {n_ok:,}")
    print(f"  errors:             {n_err:,}")
    print(f"  total:              {n_nan + n_ok + n_err:,} / {len(files):,}")
