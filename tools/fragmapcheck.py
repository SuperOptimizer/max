"""fragmapcheck.py FRAGDIR MAP.parquet...: an exposed surface's infrared ink (surf.npz in the scan's own voxels, face.npz) against the team's 2 um ink map carried to the same scan (HercuLabels' rows). For the
place only, a map never becomes a label. Share of the map's ink points under the photograph's paint less that of its blank points, as drawn and moved."""
import sys, numpy as np, pyarrow.parquet as pq
from scipy.spatial import cKDTree
d = sys.argv[1]; s = np.load(d + "/surf.npz"); p, m, i = s["p"], s["mask"] > .5, s["ink"] > .5; PX = int(s["step"]) * float(s["um"]) / 1000; k = m & np.isfinite(p).all(-1); k[1::2] = False; k[:, 1::2] = False; c = np.argwhere(k); T = cKDTree(p[k])
for n in sys.argv[2:]:
    t = pq.read_table(n, columns=["label", "points_zyx"]); l = np.array(t["label"].to_pylist()) == "ink"; a = t["points_zyx"].combine_chunks(); o = a.offsets.to_numpy(); P = a.values.values.to_numpy().reshape(-1, 3)[o[0]:o[-1]]; L = np.repeat(l, np.diff(o)); r, j = T.query(P, distance_upper_bound=6); g = np.isfinite(r); L, q = L[g], c[j[g]]
    if g.sum() < 200: print(n.split("/")[-1], "no points here", g.sum()); continue
    def sc(y, x): u, v = q[:, 0] - y, q[:, 1] - x; b = (u >= 0) & (v >= 0) & (u < m.shape[0]) & (v < m.shape[1]); b[b] = m[u[b], v[b]]; h = i[u[b], v[b]]; w = L[b]; return h[w].mean() - h[~w].mean() if w.sum() > 30 and (~w).sum() > 30 else np.nan
    R = {w: np.nanmean([sc(round(w / PX * np.cos(e)), round(w / PX * np.sin(e))) for e in np.arange(8) * np.pi / 4]) for w in (.05, .1, .2, .4, 1, 2)}; st = range(-60, 61, 5); G = max((np.nan_to_num(sc(y, x), nan=-1), y, x) for y in st for x in st)
    y0 = sc(0, 0); w = L; print(n.split("/")[-1], "ink points", L.sum(), "blank", (~L).sum(), "as drawn %.2f |" % y0, " ".join("%g mm %.2f" % kv for kv in R.items()), "| best at %d, %d um: %.2f" % (G[1] * PX * 1000, G[2] * PX * 1000, G[0]), "| map's ink on paint %.2f, map's blank on paint %.2f" % (i[q[w][:, 0], q[w][:, 1]].mean(), i[q[~w][:, 0], q[~w][:, 1]].mean()), flush=True)
