"""labmapvol.py MAP.zarr/LEVEL ZONE|CANVASDIR ... -- z,y,x,size ...: labmap.py's check where the map is a volume on the labels' own scan (the team's 3D ink maps of Paris 4), in the boxes given (voxels of that
level). At each fourth pixel of a canvas the map's largest value from 4 voxels inside the measured face to 2 outside; its ink is .5 or more, its blank under .1. For the place only: a map never becomes a label."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
from zr import read
i = sys.argv.index("--"); mp = sys.argv[1]; D = [d for z in sys.argv[2:i] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]; B = [list(map(int, b.split(","))) for b in sys.argv[i + 1:]]
for d in D:
    c = hlabels.Canvas(d)
    if c.side not in (1, -1): print(c.name, "no side"); continue
    H, W = c.ink.shape; st = 4; y, x = np.mgrid[0:H:st, 0:W:st]; g = labels3d.face(c, False); g = g[np.minimum(y // 4, g.shape[0] - 1), np.minimum(x // 4, g.shape[1] - 1)]; k = np.isfinite(g) & (c.vou | c.ink)[::st, ::st]; y, x, g = y[k], x[k], g[k]
    n = labels3d.up(c.normals(), y * c.s, x * c.s); q = labels3d.up(c.a, y * c.s, x * c.s); L = labels3d.up  # noqa
    q = q + n * g[:, None]; out = n * c.side; v = np.full(len(q), -1.0)
    for z0, y0, x0, s in B:
        for a in range(0, s, 256):
            for b in range(0, s, 256):
                for e in range(0, s, 256):
                    lo = np.array([z0 + a, y0 + b, x0 + e]); w = ((q >= lo + 6) & (q < lo + 250)).all(-1)   # 6 voxels off the tile's edge
                    if w.sum() < 50: continue
                    V = read(mp, *map(int, lo), 256, 256, 256).astype(np.float32); v[w] = np.max([ndi.map_coordinates(V, (q[w] + out[w] * t - lo).T, order=1) for t in np.arange(-4, 2.1, 1)], 0)
    o = v >= 0; l, m, a, b = v >= 127, (v >= 127) | (v < 26), y, x; o &= m; l, a, b = l[o], a[o], b[o]; mm = c.pxum / 1000; I, K = c.ink, c.vou | c.ink
    if l.sum() < 100: print(c.name, "too little map here", o.sum(), l.sum()); continue
    cy, cx = np.median(a[l]), np.median(b[l])
    def sc(g_, dy=0, dx=0):
        c_, s_ = np.cos(np.radians(g_)), np.sin(np.radians(g_)); u, w = np.round(cy + c_ * (a - dy - cy) - s_ * (b - dx - cx)).astype(int), np.round(cx + s_ * (a - dy - cy) + c_ * (b - dx - cx)).astype(int); k = (u >= 0) & (w >= 0) & (u < H) & (w < W); k[k] = K[u[k], w[k]]; h = I[u[k], w[k]]; m = l[k]
        return h[m].mean() - h[~m].mean() if m.sum() > 30 and (~m).sum() > 30 else np.nan
    S = {r: np.nanmean([sc(0, r / mm * np.cos(t), r / mm * np.sin(t)) for t in np.arange(8) * np.pi / 4]) for r in (.1, .2, .4, 1, 2)}; T = {g_: np.nanmean([sc(g_), sc(-g_)]) for g_ in (1, 2, 5, 10)}
    G = max((np.nan_to_num(sc(g_, u, w), nan=-1), -abs(g_), -abs(u) - abs(w), g_, u, w) for g_ in (-10, -5, -2, -1, 0, 1, 2, 5, 10) for u in range(-40, 41, 10) for w in range(-40, 41, 10))
    print(c.name, "map's ink", l.sum(), "blank", (~l).sum(), "as drawn %.2f | moved" % sc(0), " ".join("%g mm %.2f" % e for e in S.items()), "| turned", " ".join("%d deg %.2f" % e for e in T.items()), "| best turn %d, shift %.2f %.2f mm: %.2f" % (G[3], G[4] * mm, G[5] * mm, G[0]), flush=True)
