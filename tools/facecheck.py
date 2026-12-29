"""facecheck.py CT.zarr/LEVEL ZONE|CANVASDIR ... [-- PLACES (6)]: is the written face labels3d.py uses the edge of the papyrus? Per canvas: the share of painted and of blank pixels
whose face is known (the rest is never written), how far the mesh lies outward of that face (quartiles, voxels), and at PLACES spots of 96^3 on painted pixels the CT along the outward normal:
the share of pixels where papyrus 2 voxels inside is brighter than what lies 2 voxels outside by 15 or more, at our face and at the mesh. Last a line for the zone."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
from zr import read
a = sys.argv[1:]; n = 6
if "--" in a: n = int(a[a.index("--") + 1]); a = a[:a.index("--")]
gone = set(open(a[0] + "/absent.txt").read().split()) if os.path.exists(a[0] + "/absent.txt") else set(); memo = {}
def shard(k):
    if k not in memo: memo[k] = "c/%d/%d/%d" % k in gone or os.path.exists(a[0] + "/c/%d/%d/%d" % k)
    return memo[k]
def here(q): b = [sorted({int(max(v - 49, 0)) // 1024, int(v + 49) // 1024}) for v in q]; return all(shard((i, j, l)) for i in b[0] for j in b[1] for l in b[2])
G = []; r = np.random.default_rng(1)
for d in [d for z in a[1:] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
    c = hlabels.Canvas(d)
    if c.side not in (1, -1): print(c.name, "no side"); continue
    g = labels3d.face(c, False) * c.side; st = 3; i, j = np.nonzero(c.vou[::st, ::st] | c.ink[::st, ::st]); i, j = i * st, j * st; I = c.ink[i, j]; f = g[np.minimum(i // 4, g.shape[0] - 1), np.minimum(j // 4, g.shape[1] - 1)]
    k = np.isfinite(f); p = labels3d.up(c.a, i * c.s, j * c.s); q = labels3d.up(c.normals(), i * c.s, j * c.s) * c.side; ok = np.isfinite(p).all(-1); A = (st * c.pxum * 1e-4) ** 2; h = [[], []]
    U = np.nonzero(I & ok & k)[0]; U = U[r.permutation(len(U))[:20000]]; U = U[[here(p[u]) for u in U]] if len(U) else U   # only where the CT was fetched
    for u in U[:n]:
        o = np.maximum(np.round(p[u]).astype(int) - 48, 0); w = ok & k & ((p > o + 12) & (p < o + 84)).all(-1); b = read(a[0], *map(int, o), 96, 96, 96).astype(np.float32)
        if not w.any() or not b.any(): continue
        e = lambda t: ndi.map_coordinates(b, (p[w] + q[w] * np.asarray(t)[..., None] - o).T, order=1)
        h[0].append(np.mean(e(f[w] - 2) > e(f[w] + 2) + 15)); h[1].append(np.mean(e(np.full(w.sum(), -2.)) > e(np.full(w.sum(), 2.)) + 15))
    m = -f[k]; row = [I.sum() * A, (~I).sum() * A, k[I].mean() if I.any() else np.nan, k[~I].mean() if (~I).any() else np.nan, *(np.percentile(m, [5, 25, 50, 75, 95]) if k.any() else [np.nan] * 5), np.mean(h[0]) if h[0] else np.nan, np.mean(h[1]) if h[1] else np.nan, len(h[0])]
    G.append(row); print(c.zone, c.name[-40:], "ink %.2f blank %.2f cm2 face known %.2f %.2f | mesh outward of it %.1f %.1f %.1f %.1f %.1f | edge at our face %.2f at the mesh %.2f (%d places)" % tuple(row), flush=True)
G = np.array(G, float); w = G[:, 0]; print("ALL %d canvases: ink %.2f, of it written %.2f; blank %.2f, of it %.2f; mesh median outward %.1f (5 to 95%% of canvases %.1f to %.1f); edge at our face %.2f, at the mesh %.2f; %d places" % (len(G), w.sum(), np.nansum(w * G[:, 2]) / w.sum(), G[:, 1].sum(), np.nansum(G[:, 1] * G[:, 3]) / max(G[:, 1].sum(), 1e-9), np.nanmedian(G[:, 6]), *np.nanpercentile(G[:, 6], [5, 95]), np.nanmean(G[:, 9]), np.nanmean(G[:, 10]), G[:, 11].sum()))
