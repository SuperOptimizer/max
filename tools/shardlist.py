"""shardlist.py ZARR/LEVEL LABELS.zarr UM OUT.tsv SCROLL: the CT shards the trainer's crops round these labels can need (cropcover.py's reckoning), with their sizes on the mirror (HEAD; 0: empty there): path in the
volume, bytes. What is on the laptop is not asked again."""
import json, os, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numcodecs import Zstd
ct, la, um, out, scroll = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]; R = .5 * 9.6 / um * 191; c8 = la[:-5] + "-c8.zarr"; sh = json.load(open(ct + "/zarr.json"))["shape"]; B = 128; K = set(); n = 0
for f in os.listdir(c8):
    if f[0] == ".": continue
    v = np.frombuffer(Zstd().decode(open(c8 + "/" + f, "rb").read()), np.uint8).reshape(8, 16, 8, 16, 8, 16) > 0; q = np.argwhere(v.sum((1, 3, 5)) * 200 >= 4096); k = np.array([int(t) for t in f.split(".")]) * 8
    for b in (q + k) * 128:
        n += 1; g = [range(max(int(b[i] - R), 0) // 1024, min(int(np.ceil(b[i] + 128 + R)), sh[i] - 1) // 1024 + 1) for i in range(3)]; K |= {(i, j, l) for i in g[0] for j in g[1] for l in g[2]}
d, lv = os.path.split(ct); vol = os.path.basename(d)
def size(k):
    p = "%s/c/%d/%d/%d" % (lv, *k); f = d + "/" + p
    if os.path.exists(f): return p, os.path.getsize(f)
    for t in range(4):
        try: return p, int(urllib.request.urlopen(urllib.request.Request(f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{scroll}/volumes/{vol}/{p}", method="HEAD"), timeout=60).headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code == 404: return p, 0
        except Exception: pass
    raise RuntimeError(p)
with ThreadPoolExecutor(6) as e: S = list(e.map(size, sorted(K)))
open(out, "w", newline="\n").write("".join("%s\t%d\n" % s for s in S)); print(vol, lv, n, "cells,", len(S), "shards, %.2f GB," % (sum(s for _, s in S) / 1e9), sum(s == 0 for _, s in S), "empty")
