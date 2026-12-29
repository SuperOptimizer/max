"""labmap.py ZONE|CANVASDIR ... -- MAP.parquet ...: do hand labels lie where the team's published 2 um ink map (HercuLabels' team_2um_map rows, another scan of the same
papyrus) has ink? For checking places only: a map never becomes a label. A map point within 3 voxels of a canvas is laid on it; share of the map's ink points that fall in
paint less the share of its blank points that do, on vouched pixels (1 perfect, 0 chance), as drawn and with the labels moved by .1 to 3 mm (mean of 8 directions) and
mirrored."""
import os, sys
import numpy as np, pyarrow.parquet as pq
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
i = sys.argv.index("--"); D = [d for z in sys.argv[1:i] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]; M = []
for f in sys.argv[i + 1:]:
    t = pq.read_table(f, columns=["label", "points_zyx"]); l = np.array(t["label"].to_pylist()) == "ink"; c = t["points_zyx"].combine_chunks(); o = c.offsets.to_numpy(); p = c.values.values.to_numpy().reshape(-1, 3)
    n = np.diff(o); M.append((p[o[0]:o[-1]], np.repeat(l, n)))
P = np.concatenate([a for a, _ in M]); L = np.concatenate([b for _, b in M])
print("zone canvas ink_points blank_points as_drawn | moved .1 .2 .4 1 2 3 mm | mirrored | best shift px (dy dx) and its score")
for d in D:
    c = hlabels.Canvas(d); st = 4; H, W = c.ink.shape; y, x = np.mgrid[0:H:st, 0:W:st]; k = ndi.binary_dilation(c.vou | c.ink, iterations=1)[::st, ::st]
    if not k.any(): continue
    y, x = y[k], x[k]; q = labels3d.up(c.a, y * c.s, x * c.s); ok = np.isfinite(q).all(-1); q, y, x = q[ok], y[ok], x[ok]; s = P / c.q if c.q > 1 else P
    lo, hi = q.min(0) - 4, q.max(0) + 4; w = ((s > lo) & (s < hi)).all(-1); s, l = s[w], L[w]
    if len(s) < 100: print(c.zone, c.name, "no map here"); continue
    r, j = cKDTree(q).query(s, distance_upper_bound=6); o = np.isfinite(r); l, a, b = l[o], y[j[o]], x[j[o]]; mm = c.pxum / 1000
    def sc(I, K, dy=0, dx=0):
        u, v = np.round(a - dy).astype(int), np.round(b - dx).astype(int); g = (u >= 0) & (v >= 0) & (u < H) & (v < W); g[g] = K[u[g], v[g]]; h = I[u[g], v[g]]; m = l[g]
        return (h[m].mean() - h[~m].mean(), int(m.sum()), int((~m).sum())) if m.sum() > 30 and (~m).sum() > 30 else (np.nan, int(m.sum()), int((~m).sum()))
    I, K = c.ink, c.vou | c.ink; e = sc(I, K); S = [np.nanmean([sc(I, K, r / mm * np.cos(t), r / mm * np.sin(t))[0] for t in np.arange(8) * np.pi / 4] + [np.nan]) for r in (.1, .2, .4, 1, 2, 3)]
    cy, cx = np.median(a[l]), np.median(b[l])
    def turn(g_, dy=0, dx=0):   # the labels turned about the middle of the map's ink, then moved
        c_, s_ = np.cos(np.radians(g_)), np.sin(np.radians(g_)); u, v = np.round(cy + c_ * (a - dy - cy) - s_ * (b - dx - cx)).astype(int), np.round(cx + s_ * (a - dy - cy) + c_ * (b - dx - cx)).astype(int); g = (u >= 0) & (v >= 0) & (u < H) & (v < W); g[g] = K[u[g], v[g]]; h = I[u[g], v[g]]; m = l[g]
        return h[m].mean() - h[~m].mean() if m.sum() > 30 and (~m).sum() > 30 else np.nan
    TU = {g_: np.nanmean([turn(g_), turn(-g_)]) for g_ in (1, 2, 5, 10)}; B = max((np.nan_to_num(turn(g_, u, v), nan=-1), -abs(g_), -abs(u) - abs(v), g_, u, v) for g_ in (-10, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10) for u in range(-30, 31, 10) for v in range(-30, 31, 10))
    G = max(((np.nan_to_num(sc(I, K, u, v)[0], nan=-1), u, v) for u in range(-40, 41, 5) for v in range(-40, 41, 5)))
    print(c.zone, c.name, e[1], e[2], "%.2f" % e[0], "|", *("%.2f" % v for v in S), "|", "%.2f %.2f" % (sc(I[::-1], K[::-1])[0], sc(I[:, ::-1], K[:, ::-1])[0]), "|", G[1], G[2], "%.2f" % G[0], "| turned 1 2 5 10 deg", *("%.2f" % v for v in TU.values()), "| best turn %d, shift %.2f %.2f mm: %.2f" % (B[3], B[4] * mm, B[5] * mm, B[0]), flush=True)
