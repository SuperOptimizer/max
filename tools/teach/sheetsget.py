"""sheetsget.py SCROLL SET OUT: our own sheets (volcomp mirror, SCROLL/segments/SET): sheets.tsv and each sheet's x, y, z.tif, meta.json and filled.png into OUT/NAME/."""
import os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
s, n, O = sys.argv[1:4]; B = f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{s}/segments/{n}/"; os.makedirs(O, exist_ok=True)
def get(p):
    f = f"{O}/{p}"
    if os.path.exists(f): return 0
    os.makedirs(os.path.dirname(f), exist_ok=True)
    for t in range(6):
        try: b = urllib.request.urlopen(urllib.request.Request(B + p, headers={"User-Agent": "zarr-fetch"}), timeout=120).read(); break
        except OSError as e: err = e
    else: raise SystemExit(f"{p}: {err}")
    open(f + ".p", "wb").write(b); os.replace(f + ".p", f); return len(b)
get("sheets.tsv"); N = [l.split("\t")[0] for l in open(O + "/sheets.tsv").read().split("\n")[1:] if l]
with ThreadPoolExecutor(6) as e: print(len(N), "sheets, %.0f MB" % (sum(e.map(get, [f"{k}/{f}" for k in N for f in ("x.tif", "y.tif", "z.tif", "meta.json", "filled.png")])) / 1e6))
