"""labshift.py CT/LEVEL ZONE|CANVASDIR ...: for canvases no ink map reaches: does the paint lie on the ink the scan itself shows? The scan at the measured face (mean of 2 voxels in to the face), slow changes
removed; ink less blank in its spread, in place and with the paint moved .5, .75 and 1 mm in 12 directions and turned +-4 and +-8 degrees. At 9 um the signal is weak: one canvas may show nothing, a set of
them should. z: in place less the mean of the moved, in the moved ones' spread."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
from fraglab import tiles
import json
ct = sys.argv[1]; j = ct + "/zarr.json"; shape = json.load(open(j if os.path.exists(j) else ct + "/.zarray"))["shape"]; Z = []; N0 = []; NM = []; gs = ndi.gaussian_filter
for d in [d for z in sys.argv[2:] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
    c = hlabels.Canvas(d)
    if c.side not in (1, -1): continue
    H, W = c.ink.shape; y, x = np.mgrid[0:H:2, 0:W:2]; g = labels3d.face(c, False); g = g[np.minimum(y // 4, g.shape[0] - 1), np.minimum(x // 4, g.shape[1] - 1)]; I, V = c.ink[::2, ::2], (c.vou | c.ink)[::2, ::2]; k = np.isfinite(g) & V
    if (I & k).sum() < 2000: continue
    q, n = np.zeros((*y.shape, 3)), np.zeros((*y.shape, 3)); q[k] = labels3d.up(c.a, y[k] * c.s, x[k] * c.s); n[k] = labels3d.up(c.normals(), y[k] * c.s, x[k] * c.s); k &= np.isfinite(q).all(-1) & np.isfinite(n).all(-1); q[~k] = 0; n[~k] = 0; q = q + n * np.nan_to_num(g)[..., None]
    P = tiles(ct, shape, q, n * c.side, k, (-2, -1, 0)).mean(0); k &= P > 0; bl = (k & ~I).astype(np.float32); m = gs(np.where(k & ~I, P, 0), 40) / np.maximum(gs(bl, 40), 1e-3); F = np.where(k, P - m, 0); F = np.clip(F, *np.percentile(F[k], [2, 98])); F /= F[k].std(); px = c.pxum * 2 / 1000
    yi, xi = np.nonzero(I)[0], np.nonzero(I)[1]; r = np.random.default_rng(0); s = r.permutation(len(yi))[:60000]; yi, xi = yi[s], xi[s]; yb, xb = np.nonzero(V & ~I); s = r.permutation(len(yb))[:60000]; yb, xb = yb[s], xb[s]; cy, cx = yi.mean(), xi.mean()
    def con(dy, dx, a=0):
        o = []
        for u, v in ((yi, xi), (yb, xb)): e, f = np.cos(np.radians(a)), np.sin(np.radians(a)); p, t = np.rint(cy + e * (u - cy) - f * (v - cx) + dy).astype(int), np.rint(cx + f * (u - cy) + e * (v - cx) + dx).astype(int); w = (p >= 0) & (t >= 0) & (p < F.shape[0]) & (t < F.shape[1]); w[w] = k[p[w], t[w]]; o.append(F[p[w], t[w]].mean() if w.sum() > 300 else np.nan)
        return o[0] - o[1]
    z0 = con(0, 0); mv = np.array([con(r_ / px * np.sin(t), r_ / px * np.cos(t)) for r_ in (.5, .75, 1) for t in np.arange(12) * np.pi / 6]); tu = [np.nanmean([con(0, 0, a), con(0, 0, -a)]) for a in (4, 8)]
    if np.isfinite(mv).sum() < 10: continue
    z = (z0 - np.nanmean(mv)) / np.nanstd(mv); Z.append(z); N0.append(z0); NM.append(np.nanmean(mv)); print(c.name, "ink cells", int((I & k).sum()), "in place %+.3f moved %+.3f +- %.3f z %+.1f | turned 4, 8 deg %+.3f %+.3f" % (z0, np.nanmean(mv), np.nanstd(mv), z, *tu), flush=True)
Z = np.array(Z); print("ALL", len(Z), "canvases: contrast in place mean %+.3f, moved %+.3f; z median %+.1f, above 1 on %.2f, below -1 on %.2f" % (np.mean(N0), np.mean(NM), np.median(Z), (Z > 1).mean(), (Z < -1).mean()))
