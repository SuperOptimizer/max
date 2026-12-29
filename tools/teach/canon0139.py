"""canon0139.py S0139: the published canonical map of 0139 against herculaneum-strips' complete letters, at 0841's cutoff (.91) and as score.py counts: each strips node (tools/strips.py canvases, native voxels) goes to the
segment mesh within 4 voxels along the normal, and reads the full map there. A canvas is a place if 100 nodes or more of ink and of blank land. Printed for canvases within 2.5 mm of a stos scribble too, apart; the
strokes are some net's map over a cutoff, perhaps this one's: an upper mark. Also the turn of each segment's normals (d_row x d_col) against the strips', which point outward."""
import glob, os, sys, collections
import numpy as np, tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, "tools"); import stos; from stripface import load, normals; from teachcmp import auc
r = stos.Reg("PHerc0139"); D = []
for d in sorted(glob.glob("dl/strips/c/PHerc0139/*")):
    a, ok, m = load(d); n = normals(a); r4 = lambda x: x.reshape(ok.shape[0], 4, ok.shape[1], 4).mean((1, 3)); I = r4(m["ink"].astype(float)); V = r4(m["vouched"].astype(float)); q = ok & ((I > .99) | (V > .99) & (ndi.binary_dilation(I > 0, iterations=2) == 0)); D.append((os.path.basename(d), a[q].astype(np.float64), n[q], I[q] > .5))
if "--scribbles" in sys.argv:   # stos' hand-drawn scribbles in place of the strips' canvases, each scribble a group
    D = [(l, r.native(p), None, np.full(len(p), l == "ink")) for _, i, l, g, p in stos.rows("PHerc0139") if not g and l in ("ink", "no_ink")]; D = [(n, p, np.zeros_like(p), y) for n, p, _, y in D]
S = cKDTree(np.concatenate([r.native(p)[::4] for _, _, _, g, p in stos.rows("PHerc0139") if not g])); P = np.concatenate([x[1] for x in D]); Q = np.concatenate([x[2] for x in D]); K = np.repeat(np.arange(len(D)), [len(x[1]) for x in D]); y = np.concatenate([x[3] for x in D]); val = np.full(len(P), np.nan); T = cKDTree(P); lo, hi = P.min(0) - 20, P.max(0) + 20
for d in sorted(glob.glob(sys.argv[1] + "/*/")):
    p = np.stack([tifffile.imread(f"{d}fine/{c}.tif") for c in "zyx"], -1).astype(np.float64); ok = (p > 0).all(-1); g = np.full(p.shape, np.nan); g[ok] = r.native(p[ok]); n = normals(np.where(ok[..., None], g, -1)) if 0 else np.cross(*np.gradient(np.where(ok[..., None], g, np.nan), axis=(0, 1))); n /= np.linalg.norm(n, axis=-1, keepdims=True); ok &= np.isfinite(n).all(-1); ij = np.argwhere(ok); G = cKDTree(g[ok]); t, k = G.query(P, distance_upper_bound=6); h = np.nonzero(np.isfinite(t))[0]; k = k[h]
    if not len(h): continue
    v = P[h] - g[ok][k]; dn = (v * n[ok][k]).sum(1); i, j = ij[k].T; e = [np.where(np.isfinite(x), x, 0) for x in (g[np.minimum(i + 1, len(g) - 1), j] - g[i, j], g[i, np.minimum(j + 1, g.shape[1] - 1)] - g[i, j])]; f = [(v * x).sum(1) / np.maximum((x * x).sum(1), 1) for x in e]; good = (np.abs(dn) < 4) & (np.abs(f[0]) < 1.2) & (np.abs(f[1]) < 1.2); h, i, j, dn, k = h[good], i[good], j[good], dn[good], k[good]; f = [x[good] for x in f]
    if len(h) < 200: continue
    m = tifffile.memmap(d + "canon.tif") if 0 else tifffile.imread(d + "canon.tif"); a, b = ((x + z) * 20 for x, z in ((i, f[0]), (j, f[1]))); val[h] = m[np.clip(a.astype(int), 0, m.shape[0] - 1), np.clip(b.astype(int), 0, m.shape[1] - 1)] / 255.; print(os.path.basename(d[:-1])[15:], "map", m.shape, "mesh x 20", (len(g) * 20, g.shape[1] * 20), len(h), "nodes; normals with the strips' %.2f; off by %.1f voxels" % (((n[ok][k] * Q[h]).sum(1) > 0).mean(), np.median(dn)), flush=True); del m
if "--scribbles" in sys.argv:
    G = np.array([(np.nanmean(val[K == c]), np.nanmean((val[K == c] > .91)[np.isfinite(val[K == c])]), y[K == c][0], np.isfinite(val[K == c]).sum()) for c in range(len(D)) if np.isfinite(val[K == c]).sum() >= 5]); I = G[:, 2] > 0
    print("scribbles", I.sum(), "ink,", (~I).sum(), "blank: AUC of a scribble's mean %.3f; coverage %.3f, blank called ink %.4f (means over scribbles)" % (auc(G[:, 0], I), G[I, 1].mean(), G[~I, 1].mean())); raise SystemExit
for name, far in (("over 2.5 mm from stos' scribbles", True), ("nearer", False)):
    R = []
    for c in range(len(D)):
        s = (K == c) & np.isfinite(val); u, l = val[s], y[s]
        if l.sum() < 100 or (~l).sum() < 100 or (S.query(P[s])[0].min() * 9.362 > 2500) != far: continue
        w = u > .91; R.append((auc(u, l), w[l].mean(), w[~l].mean()))
    R = np.array(R); pr = .2 * R[:, 1] / (.2 * R[:, 1] + .8 * R[:, 2] + 1e-12); se = lambda x: "%.3f +- %.3f" % (np.nanmean(x), np.nanstd(x, ddof=1) / len(x) ** .5); print(name, len(R), "places: AUC", se(R[:, 0]), "coverage", se(R[:, 1]), "precision", se(np.where(R[:, 1] + R[:, 2] > 0, pr, np.nan)), "blank called ink", se(R[:, 2]))
