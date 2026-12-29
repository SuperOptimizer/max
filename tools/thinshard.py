"""thinshard.py OUT: the 128^3 pieces of Paris 4's scan (9.6 um level) that hold the organisers' painted surface, read out of the server's 1024^3 shards by ranges and written as small shards of the same zarr
(what was not fetched is marked missing and reads 0). For the review's pictures only: training needs whole crops."""
import collections, json, os, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels
U = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/"; out = sys.argv[1]; T = np.array([0x82f63b78 if 0 else 0], np.uint32)
tab = []
for i in range(256):
    c = i
    for _ in range(8): c = (c >> 1) ^ (0x82f63b78 if c & 1 else 0)
    tab.append(c)
def crc(b):
    c = 0xffffffff
    for x in b: c = tab[(c ^ x) & 255] ^ (c >> 8)
    return (c ^ 0xffffffff).to_bytes(4, "little")
def get(u, r=None):
    for t in range(20):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch", **({"Range": r} if r else {})}), timeout=15) as f: return f.read()
        except OSError as e:
            if getattr(e, "code", 0) in (403, 404): return None
    raise SystemExit("gave up")
W = collections.defaultdict(set)
for d in hlabels.canvases(["organisers_2um_phercparis4"]):
    if "20231016151002" in d: continue
    c = hlabels.Canvas(d); m = ndi.binary_dilation((c.vou | c.ink)[::8, ::8], iterations=8); i, j = np.nonzero(m); i = np.minimum((i * 8 * c.s).astype(int), c.a.shape[0] - 1); j = np.minimum((j * 8 * c.s).astype(int), c.a.shape[1] - 1); p = c.a[i, j]; p = p[np.isfinite(p).all(-1)]
    for o in np.ndindex(2, 2, 2):
        for k in np.unique(((p + (np.array(o) * 2 - 1) * 8) // 128).astype(int), axis=0): W[tuple(int(v) for v in k // 8)].add(tuple(int(v) for v in k % 8))
n = sum(map(len, W.values())); print(len(W), "shards", n, "pieces, about", n * .31 / 1024, "GB", flush=True)
if "--go" not in sys.argv: sys.exit()
os.makedirs(out, exist_ok=True); open(out + "/zarr.json", "wb").write(get(U + "zarr.json")); tot = [0]
def shard(k):
    f = f"{out}/c/{k[0]}/{k[1]}/{k[2]}"; u = U + f"c/{k[0]}/{k[1]}/{k[2]}"
    if os.path.exists(f): return
    b = get(u, f"bytes=-{512 * 16 + 4}")
    if b is None: return
    I = np.frombuffer(b[:-4], "<u8").reshape(512, 2); N = np.full((512, 2), 2 ** 64 - 1, "<u8"); S = sorted((int(I[q, 0]), int(I[q, 1]), q) for q in (a * 64 + b_ * 8 + c for a, b_, c in W[k]) if I[q, 1] != 2 ** 64 - 1); R = []
    for o, l, q in S:   # neighbours within 100 KB in one read of at most 1.5 MB
        if R and o - R[-1][1] < 100000 and o + l - R[-1][0] < 1500000: R[-1][1] = o + l; R[-1][2].append((o, l, q))
        else: R.append([o, o + l, [(o, l, q)]])
    D = []; pos = 0
    for a, e, L in R:
        x = get(u, f"bytes={a}-{e - 1}"); assert len(x) == e - a
        for o, l, q in L: D.append(x[o - a:o - a + l]); N[q] = pos, l; pos += l
    os.makedirs(os.path.dirname(f), exist_ok=True); i = N.tobytes(); open(f + ".tmp", "wb").write(b"".join(D) + i + crc(i)); os.replace(f + ".tmp", f); tot[0] += pos; print(k, len(S), tot[0] >> 20, "MB", flush=True)
with ThreadPoolExecutor(8) as x: list(x.map(shard, sorted(W, key=lambda k: -len(W[k]))))
print("done")
