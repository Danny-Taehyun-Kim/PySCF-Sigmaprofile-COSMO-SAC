"""Bulk CAS -> PubChem CID mapping via PUG-REST.

Input:  refit_data/all_unique_cas.csv  (cas as integer, with provenance)
Output: refit_data/cas_to_cid.csv      (cas, cas_hyphen, cid, status, name?)
        refit_data/cas_to_cid_failed.txt

Resumable: skips CAS already in cas_to_cid.csv.
Rate-limited: ThreadPoolExecutor(max_workers=5), each thread sleeps 0.5s
              -> aggregate ~10 req/s. PubChem caps at ~5/s; backs off on 429.
"""
import os, sys, csv, time, json, threading, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

REFIT = '/fs/ess/PAS3236/t3hot/pubchemqc_cosmo/refit_data'
INPUT = f'{REFIT}/all_unique_cas.csv'
OUTPUT = f'{REFIT}/cas_to_cid.csv'
FAILED = f'{REFIT}/cas_to_cid_failed.txt'

ENDPOINT = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/{cas}/cids/JSON"
HEADERS = {'User-Agent': 'PAS3236-COSMO/0.1 (academic; t3hot@osc.edu)'}


def cas_int_to_hyphen(cas_int: int) -> str:
    """50000 -> '50-00-0'; 7732185 -> '7732-18-5'."""
    s = str(int(cas_int))
    if len(s) < 4:    # no valid CAS this short
        return s
    return f"{s[:-3]}-{s[-3:-1]}-{s[-1]}"


_lock = threading.Lock()
_thread_local = threading.local()


def _per_thread_throttle(min_interval=0.5):
    """Each worker waits min_interval seconds between requests it makes."""
    last = getattr(_thread_local, 'last_call', 0.0)
    now = time.time()
    wait = min_interval - (now - last)
    if wait > 0:
        time.sleep(wait)
    _thread_local.last_call = time.time()


def lookup_one(cas_int: int, retries: int = 3):
    """Returns dict with cas, cas_hyphen, cid, status, n_cids."""
    cas_h = cas_int_to_hyphen(cas_int)
    url = ENDPOINT.format(cas=cas_h)
    for attempt in range(retries):
        _per_thread_throttle(0.5)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read())
            cids = data.get('IdentifierList', {}).get('CID', [])
            if cids:
                return {'cas': cas_int, 'cas_hyphen': cas_h,
                        'cid': cids[0],   # primary CID
                        'all_cids': '|'.join(map(str, cids)),
                        'n_cids': len(cids), 'status': 'ok'}
            else:
                return {'cas': cas_int, 'cas_hyphen': cas_h,
                        'cid': '', 'all_cids': '', 'n_cids': 0,
                        'status': 'no_cid'}
        except urllib.error.HTTPError as e:
            if e.code == 404:   # not found
                return {'cas': cas_int, 'cas_hyphen': cas_h,
                        'cid': '', 'all_cids': '', 'n_cids': 0,
                        'status': 'not_found'}
            if e.code == 429 or e.code >= 500:   # rate limit / server error
                wait = 2 ** attempt
                time.sleep(wait)
                continue
            return {'cas': cas_int, 'cas_hyphen': cas_h,
                    'cid': '', 'all_cids': '', 'n_cids': 0,
                    'status': f'http_{e.code}'}
        except Exception as e:
            time.sleep(1.0)
            if attempt == retries - 1:
                return {'cas': cas_int, 'cas_hyphen': cas_h,
                        'cid': '', 'all_cids': '', 'n_cids': 0,
                        'status': f'err_{type(e).__name__}'}
    return {'cas': cas_int, 'cas_hyphen': cas_h,
            'cid': '', 'all_cids': '', 'n_cids': 0,
            'status': 'exhausted_retries'}


def load_input_cas():
    cas_list = []
    with open(INPUT) as f:
        next(f)  # header
        for line in f:
            cas = int(line.split(',', 1)[0])
            cas_list.append(cas)
    return cas_list


def load_done():
    done = set()
    if os.path.exists(OUTPUT):
        with open(OUTPUT) as f:
            next(f, None)  # header
            for line in f:
                try: done.add(int(line.split(',', 1)[0]))
                except: pass
    return done


def main():
    all_cas = load_input_cas()
    done = load_done()
    todo = [c for c in all_cas if c not in done]
    print(f"Total CAS: {len(all_cas):,}", flush=True)
    print(f"Already done: {len(done):,}", flush=True)
    print(f"To process: {len(todo):,}", flush=True)

    write_header = not os.path.exists(OUTPUT)
    csvf = open(OUTPUT, 'a', buffering=1)   # line-buffered
    if write_header:
        csvf.write('cas,cas_hyphen,cid,all_cids,n_cids,status\n')

    n_ok = n_nf = n_err = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(lookup_one, cas): cas for cas in todo}
        for i, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            with _lock:
                csvf.write(f"{r['cas']},{r['cas_hyphen']},{r['cid']},{r['all_cids']},{r['n_cids']},{r['status']}\n")
            if r['status'] == 'ok': n_ok += 1
            elif r['status'] in ('not_found', 'no_cid'): n_nf += 1
            else: n_err += 1
            if i % 200 == 0:
                el = time.time() - t_start
                rate = i / el
                eta = (len(todo) - i) / rate / 60
                print(f"  [{i}/{len(todo)}] ok={n_ok} not_found={n_nf} err={n_err}  "
                      f"rate={rate:.1f}/s ETA={eta:.1f}min", flush=True)

    csvf.close()
    print(f"\nDone: ok={n_ok} not_found={n_nf} err={n_err}  "
          f"elapsed={(time.time()-t_start)/60:.1f}min", flush=True)


if __name__ == '__main__':
    main()
