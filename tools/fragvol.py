"""fragvol.py FRAGDIR ZARR_URL CACHE [THREADS (4)]: a DLS fragment's scan as the trainer reads it: FRAGDIR/ct.zarr, u8, 9.36 um, from level 1 (6.48 um) of the 3.24 um zarr, only the chunks
tools/fragct.py names. Grey levels: linear, 1 and 255 at the .02 and 99.98 percentiles of ten pieces of the scan, so that the dark rims this reconstruction draws round
papyrus are kept (air at 48 and papyrus at 125, as on the scrolls' scans, cut 5% of the voxels off); the trainer takes each crop's own mean and spread out. 0 beyond the papyrus and its .2 mm of air."""
import concurrent.futures as cf, itertools, json, os, sys
import numpy as np
from numcodecs import Blosc, Zstd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fragct import get, need
UM = 9.36; F = UM / 6.48
def levels(d, u, K, M):
    f = d + "/levels.json"
    if os.path.exists(f): return json.load(open(f))
    V = np.load(d + "/L4.npy").astype(np.float32); s = np.load(d + "/surf.npz"); m = (s["mask"] > .5)[::4, ::4]; q, w = s["p"][::4, ::4][m] / 16, s["n"][::4, ::4][m]; air = float(np.median(ndi.map_coordinates(V, (q + 5 * w).T, order=1)))   # open air .26 mm out: not the dark rims this reconstruction draws round papyrus
    n = np.array([M[tuple(slice(16 * v, 16 * v + 16) for v in k)].mean() for k in K]); P = []; Q = []
    for i in np.random.default_rng(1).choice(np.nonzero(n > .6)[0], 10, False):
        v = np.frombuffer(Blosc().decode(get("%s/1/%d/%d/%d" % (u, *K[i]))), "<u2").reshape((128,) * 3).astype(np.float32); Q.append(v[::2, ::2, ::2].ravel()); g = ndi.gaussian_filter(v, 2); w = g > air + .35 * (np.percentile(g, 99.5) - air)
        if w.mean() > .02: P.append(float(np.median(v[w])))
    r = dict(lo=float(np.percentile(Q, .02)), hi=float(np.percentile(Q, 99.98)), air=air, papyrus=float(np.median(P)), papyrus_each=P); json.dump(r, open(f, "w")); return r
def fetch(u, K, r, cache, n):
    os.makedirs(cache, exist_ok=True); B = 0
    def one(k):
        f = "%s/%d.%d.%d" % (cache, *k)
        if os.path.exists(f): return 0
        b = get("%s/1/%d/%d/%d" % (u, *k)); v = np.frombuffer(Blosc().decode(b), "<u2").astype(np.float32) if b else np.zeros(128 ** 3, np.float32)
        q = np.clip(np.rint(1 + 254 * (v - r["lo"]) / (r["hi"] - r["lo"])), 1, 255).astype(np.uint8); q[v == 0] = 0; q.tofile(f + ".part"); os.replace(f + ".part", f); return len(b or b"")
    with cf.ThreadPoolExecutor(n) as ex:
        for i, c in enumerate(ex.map(one, K)):
            B += c
            if i % 200 == 199: print(i + 1, "of", len(K), "%.2f GB" % (B / 1e9), flush=True)
def build(d, K, M, cache):
    shape = [int(x * 8 / F) for x in M.shape]; o = d + "/ct.zarr"; os.makedirs(o, exist_ok=True); have = set(K); n = 0; cut = np.zeros(3); z = Zstd(3); c = lambda i: (np.arange(i * 128, i * 128 + 128) + .5) * F - .5
    json.dump(dict(zarr_format=2, shape=shape, chunks=[128] * 3, dtype="|u1", compressor=dict(id="zstd", level=3), fill_value=0, filters=None, order="C", dimension_separator="."), open(o + "/.zarray", "w"))
    for k in itertools.product(*[range(-(-x // 128)) for x in shape]):
        q = [c(i) for i in k]; lo = [int(np.floor(a[0])) - 3 for a in q]; hi = [int(a[-1]) + 5 for a in q]; mm = M[np.ix_(*[np.clip(((a + .5) / 8).astype(int), 0, x - 1) for a, x in zip(q, M.shape)])]
        if not mm.any(): continue
        V = np.zeros([b - a for a, b in zip(lo, hi)], np.float32)
        for t in itertools.product(*[range(max(a, 0) // 128, (b - 1) // 128 + 1) for a, b in zip(lo, hi)]):
            if t not in have: continue
            s = [(max(a, i * 128), min(b, i * 128 + 128)) for a, b, i in zip(lo, hi, t)]; V[tuple(slice(e - a, g - a) for (e, g), a in zip(s, lo))] = np.memmap("%s/%d.%d.%d" % (cache, *t), np.uint8, "r", shape=(128,) * 3)[tuple(slice(e - i * 128, g - i * 128) for (e, g), i in zip(s, t))]
        w = np.meshgrid(*[a - b for a, b in zip(q, lo)], indexing="ij"); hole = ndi.map_coordinates((V > 0).astype(np.float32), w, order=1) < .999
        v = ndi.map_coordinates(ndi.gaussian_filter(V, .5 * (F * F - 1) ** .5), w, order=1); v = np.clip(np.rint(v), 1, 255).astype(np.uint8); v[~mm | hole] = 0
        for a, x, i in zip(range(3), shape, k):
            if x - i * 128 < 128: v[(slice(None),) * a + (slice(x - i * 128, None),)] = 0
        cut += (v == 1).sum(), (v == 255).sum(), (v > 0).sum()
        if v.any(): open("%s/%d.%d.%d" % (o, *k), "wb").write(z.encode(v.tobytes())); n += 1
    print(o, "shape", shape, "chunks", n, "| voxels at 1: %.5f, at 255: %.5f" % (cut[0] / cut[2], cut[1] / cut[2]))
if __name__ == "__main__":
    d, u, cache = sys.argv[1:4]; M, K, _, _ = need(d, u); r = levels(d, u, K, M); print(d, "1 and 255 at", r["lo"], r["hi"], "air at level %.0f papyrus %.0f" % tuple(1 + 254 * (r[k] - r["lo"]) / (r["hi"] - r["lo"]) for k in ("air", "papyrus")), "raw: air", r["air"], "papyrus", r["papyrus"], "each", [round(v) for v in r["papyrus_each"]], flush=True)
    if len(sys.argv) > 4 and sys.argv[4] == "0": sys.exit()
    fetch(u, K, r, cache, int(sys.argv[4]) if len(sys.argv) > 4 else 4); build(d, K, M, cache)
