"""naderauc.py SHEETS MAPS LABELS.zarr UM: how well the three nets rank a person's strokes on these sheets, forward and reverse: at every mesh node with a label within 8 voxels along the normal (overlap.py's labelled), the nets' p, a mean over .16 mm; AUC of ink against written-face blank for each net and their mean, by sheet and together,
with 95% from 500 draws of blocks of 20 x 20 nodes (.3 cm)."""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
S, M, V, UM = sys.argv[1:5]; UM = float(UM); sys.argv = ["x", str(UM), S, V, "/dev/null"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import overlap as o
def auc(p, y): r = rankdata(p); n = y.sum(); return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if 0 < n < len(y) else np.nan
A = {}
for f in sorted(os.listdir(M)):
    if f[-4:] != ".npz" or ".tmp" in f: continue
    k = f[:-4]; z, a = o.labelled(k); q = np.load(f"{M}/{f}"); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / 9.362; I, J = np.nonzero(z); yy, xx = I * px, J * px; ok = (yy < q["st"].shape[0]) & (xx < q["st"].shape[1]); I, J, yy, xx = I[ok], J[ok], yy[ok], xx[ok]
    if len(I) < 50: continue
    d = {n: ndi.map_coordinates(ndi.uniform_filter(q[n].astype(np.float32), 9), [yy, xx], order=1) for n in ("v3", "v4", "st", "v3r", "v4r", "str")}; g = q["st"][np.rint(yy).astype(int).clip(0, q["st"].shape[0] - 1), np.rint(xx).astype(int).clip(0, q["st"].shape[1] - 1)] > 0
    d["mean"], d["meanr"] = d["v3"] + d["v4"] + d["st"], d["v3r"] + d["v4r"] + d["str"]; y = z[I, J] == 2; A[k] = ({n: v[g] for n, v in d.items()}, y[g], np.array([int(k[1:]) * 10000 + (i // 20) * 100 + j // 20 for i, j in zip(I, J)])[g])
    print(k, "nodes", g.sum(), "ink", y[g].sum(), " ".join("%s %.3f" % (n, auc(v[g], y[g])) for n, v in d.items()))
P = {n: np.concatenate([a[0][n] for a in A.values()]) for n in next(iter(A.values()))[0]}; y = np.concatenate([a[1] for a in A.values()]); b = np.concatenate([a[2] for a in A.values()]); u, i = np.unique(b, return_inverse=True); G = [np.flatnonzero(i == j) for j in range(len(u))]; g = np.random.default_rng(1)
for n, p in P.items(): D = [auc(p[w], y[w]) for w in (np.concatenate([G[j] for j in g.integers(0, len(G), len(G))]) for _ in range(500))]; print("ALL", n, "%.3f (%.3f to %.3f)" % (auc(p, y), *np.nanpercentile(D, (2.5, 97.5))), "p on ink %.3f, on blank %.3f" % tuple((p[y == t].mean() / (3 if n[:4] == "mean" else 1) - 1) / 254 for t in (True, False)))
