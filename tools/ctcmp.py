"""ctcmp.py SCROLL VOLUME LIST.tsv: (on the ink machine) the shards LIST names (path in the volume, tab, bytes) fetched a second time from the scans' server, which gives no checksums, and compared byte by byte with /root/lab/ct/VOLUME. One that
differs is fetched a third time: if that agrees with the second it takes the place of ours. Ends with 1 if any is missing or in doubt"""
import os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
sc, v, lst = sys.argv[1:]; U = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{sc}/volumes/{v}/"; D = os.environ.get("CT", "/root/lab/ct") + f"/{v}/"; K = [l.split("\t")[0].strip() for l in open(lst) if "/c/" in l]
def get(u, p):
    for k in range(9):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=60) as r, open(p, "wb") as f:
                n = 0
                while b := r.read(1 << 20): f.write(b); n += len(b)
                if n == int(r.headers["Content-Length"]): return True
        except urllib.error.HTTPError as e:
            if e.code == 404: return False
        except OSError: pass
        time.sleep(min(5 * 2 ** k, 120))
    return False
def same(a, b):
    if os.path.getsize(a) != os.path.getsize(b): return False
    with open(a, "rb") as f, open(b, "rb") as g:
        while x := f.read(1 << 22):
            if x != g.read(1 << 22): return False
    return True
def one(k):
    p = D + k; t = f"/root/ctcmp-{os.getpid()}-{threading.get_ident()}"
    try:
        if not os.path.exists(p): return "missing " + k
        if not get(U + k, t + "a"): return "no second copy of " + k
        if same(p, t + "a"): return None
        if get(U + k, t + "b") and same(t + "a", t + "b"): os.replace(t + "a", p); return "MENDED " + k
        return "in doubt " + k
    finally:
        for x in "ab":
            if os.path.exists(t + x): os.remove(t + x)
with ThreadPoolExecutor(8) as ex: R = [r for r in ex.map(one, K) if r]
print("\n".join(R)); print(f"{v}: {len(K)} files compared, {sum(r[0] == 'M' for r in R)} mended, {sum(r[0] != 'M' for r in R)} bad"); sys.exit(any(r[0] != "M" for r in R))
