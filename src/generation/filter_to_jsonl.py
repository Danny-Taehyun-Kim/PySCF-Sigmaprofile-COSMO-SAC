"""Stream all 4 chunks, apply Filter X, write lean JSONL."""
import os, sys, time, json, glob
from collections import Counter

import ijson.backends.yajl2_c as ijson

CHUNK_DIR = "/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/data/raw_chunks/data/b3lyp_pm6_chnopsfcl300nosalt/train"
OUT = "/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/data/filtered_500k.jsonl"

chunks = sorted(glob.glob(f"{CHUNK_DIR}/*.json"))


if __name__ == "__main__":
    assert len(chunks) == 4, f"expected 4 chunks, got {len(chunks)}"
    print(f"Processing {len(chunks)} chunks:")
    for c in chunks: print(f"  {os.path.basename(c)} ({os.path.getsize(c)/1e9:.2f} GB)")

    def bucket_idx(h):
        if h <= 10: return 0
        if h <= 15: return 1
        if h <= 21: return 2
        return 3

    n_total = 0
    n_pass = 0
    buckets = Counter()
    mass_buckets = Counter()
    heavy_dist = Counter()
    t0 = time.time()

    with open(OUT, 'w') as out_f:
        for ci, chunk in enumerate(chunks):
            print(f"\n[chunk {ci+1}/{len(chunks)}] {os.path.basename(chunk)}", flush=True)
            ct = time.time()
            cn = 0
            cp = 0
            with open(chunk, 'rb') as f:
                for rec in ijson.items(f, 'item'):
                    n_total += 1; cn += 1
                    try:
                        h = int(rec['heavy-atom-count'])
                        m = float(rec['molecular-mass'])
                        c = int(rec['pubchem-charge'])
                        mu = int(rec['multiplicity'])
                    except (KeyError, TypeError, ValueError):
                        continue

                    if not (h <= 25 and m <= 250 and c == 0 and mu == 1):
                        continue

                    # reshape coords: flat 3N -> N x 3
                    coords = rec['coordinates']
                    zs = rec['atomic-numbers']
                    N = len(zs)
                    if len(coords) != 3*N:
                        continue
                    xyz = [[float(coords[3*i]), float(coords[3*i+1]), float(coords[3*i+2])] for i in range(N)]

                    out_rec = {
                        'cid': int(rec['cid']),
                        'atomic_numbers': [int(z) for z in zs],
                        'coordinates': xyz,
                        'heavy_atom_count': h,
                        'molecular_mass': m,
                        'smiles': rec.get('pm6-obabel-canonical-smiles', ''),
                        'formula': rec.get('formula', ''),
                    }
                    out_f.write(json.dumps(out_rec, separators=(',',':')) + '\n')

                    n_pass += 1; cp += 1
                    buckets[bucket_idx(h)] += 1
                    heavy_dist[h] += 1

                    if n_pass % 100000 == 0:
                        el = time.time() - t0
                        print(f"  ... {n_pass:,} passed ({el:.0f}s, {n_pass/el:.0f} pass/s)", flush=True)

            ce = time.time() - ct
            print(f"  chunk done: {cn:,} read, {cp:,} passed ({100*cp/cn:.1f}%), {ce:.1f}s", flush=True)

    elapsed = time.time() - t0
    out_size = os.path.getsize(OUT)

    print(f"\n=== SUMMARY ===")
    print(f"Total records read: {n_total:,}")
    print(f"Filter X passed:    {n_pass:,} ({100*n_pass/n_total:.2f}%)")
    print(f"Output file:        {OUT}")
    print(f"Output size:        {out_size/1e6:.1f} MB ({out_size/n_pass:.0f} bytes/mol avg)")
    print(f"Elapsed:            {elapsed:.1f}s ({n_total/elapsed:.0f} rec/s)")

    print(f"\nHeavy-atom buckets (passed mols):")
    labels = ['1-10', '11-15', '16-21', '22-30']
    for i, lbl in enumerate(labels):
        pct = 100*buckets[i]/n_pass if n_pass else 0
        print(f"  {lbl:>5}: {buckets[i]:>9,} ({pct:5.2f}%)")

    print(f"\nHeavy-atom histogram (per-value):")
    for h in sorted(heavy_dist.keys()):
        print(f"  h={h:>2}: {heavy_dist[h]:>8,}  {'*'*int(50*heavy_dist[h]/max(heavy_dist.values()))}")

    # Save provenance
    prov = {
        'output': OUT, 'output_size_bytes': out_size,
        'total_read': n_total, 'total_passed': n_pass,
        'pass_rate': n_pass/n_total,
        'filter': 'heavy-atom-count<=25 AND molecular-mass<=250 AND pubchem-charge==0 AND multiplicity==1',
        'chunks': [os.path.basename(c) for c in chunks],
        'heavy_atom_buckets': dict(buckets),
        'heavy_atom_histogram': dict(heavy_dist),
        'parse_seconds': elapsed,
    }
    with open('/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/logs/filtered_500k_provenance.json', 'w') as f:
        json.dump(prov, f, indent=2)
    print(f"\nProvenance saved.")
