"""readback.py URL [N]: every file of a public folder fetched over HTTPS and held against the folder's own files.tsv (name, bytes, sha256), N at a time; the last line says how many are the same"""
import sys, hashlib, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
U = sys.argv[1].rstrip("/") + "/"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 12; t0 = time.time()
op = lambda f: urllib.request.urlopen(urllib.request.Request(U + urllib.parse.quote(f) + "?t=%d" % time.time(), headers={"User-Agent": "python"}), timeout=30)
T = [l.split("\t") for l in op("files.tsv").read().decode().split("\n")[1:] if l.strip()]
def one(r):
    f, n, h = r[0], int(r[1]), r[2].strip()
    for k in range(6):
        try:
            g = hashlib.sha256(); m = 0
            with op(f) as a:
                while d := a.read(1 << 18): g.update(d); m += len(d)
            if m == n and g.hexdigest() == h: return f, n, "same"
            why = f"{m} bytes, another hash" if m == n else f"{m} of {n} bytes"
        except Exception as e: why = type(e).__name__ + " " + str(getattr(e, "code", ""))
        time.sleep(3 * 2 ** k)
    return f, n, "NOT THE SAME: " + why
bad = b = c = 0
with ThreadPoolExecutor(N) as p:
    for f, n, s in p.map(one, T): b += n; c += s == "same"; bad += s != "same"; s == "same" or print(f, s, flush=True)
print(f"{'READ BACK' if not bad else 'NOT WHOLE'} {c} of {len(T)} files the same, {b / 1e9:.2f} GB, {time.time() - t0:.0f} s", flush=True)
