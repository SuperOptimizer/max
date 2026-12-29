"""labwidth.py ZONE|CANVASDIR ... -- MAP.parquet ...: are the painted strokes as wide as the ink? The team's 2 um map (another scan; its blank points lie .15 mm or more from its own ink, its ink
points on the strokes' centre lines) laid on the canvases as in labmap.py: by depth into the paint from its edge (mm, negative outside) the counts of the map's blank and ink points and
blank's share. True width: blank ends where the paint begins; painted too wide: blank reaches into it. Also the paint's median full width along its middle line."""
import os, sys
import numpy as np, pyarrow.parquet as pq
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
i = sys.argv.index("--"); M = []; E = np.arange(-.4, .45, .05); N = np.zeros((2, len(E) - 1), int); W = []
for f in sys.argv[i + 1:]:
    t = pq.read_table(f, columns=["label", "points_zyx"]); l = np.array(t["label"].to_pylist()) == "ink"; c = t["points_zyx"].combine_chunks(); o = c.offsets.to_numpy(); M.append((c.values.values.to_numpy().reshape(-1, 3)[o[0]:o[-1]], np.repeat(l, np.diff(o))))
P = np.concatenate([a for a, _ in M]); L = np.concatenate([b for _, b in M])
for d in [d for z in sys.argv[1:i] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
    c = hlabels.Canvas(d); y, x = np.nonzero(c.vou[::4, ::4]); y, x = y * 4, x * 4; q = labels3d.up(c.a, y * c.s, x * c.s); ok = np.isfinite(q).all(-1); q, y, x = q[ok], y[ok], x[ok]
    if not len(q) or not c.ink.any(): continue
    s = P / c.q; w = ((s > q.min(0) - 4) & (s < q.max(0) + 4)).all(-1)
    if w.sum() < 100: continue
    r, j = cKDTree(q).query(s[w], distance_upper_bound=5); k = np.isfinite(r)
    if k.sum() < 100: continue
    mm = c.pxum / 1000; a, b = max(y.min() - 60, 0), max(x.min() - 60, 0); I = c.ink[a:y.max() + 60, b:x.max() + 60]; D = ndi.distance_transform_edt(I) - ndi.distance_transform_edt(~I); D = (D - np.sign(D) * .5) * mm; v, l = D[y[j[k]] - a, x[j[k]] - b], L[w][k]
    for u in (0, 1): N[u] += np.histogram(v[l == u], E)[0]
    R = D[(D == ndi.maximum_filter(D, 5)) & (D > .08)]; W.append((len(R), 2 * np.median(R) if len(R) else np.nan)); print(c.name[-45:], "paint width %.2f mm" % W[-1][1], int(k.sum()), "map points", flush=True)
print("depth into paint, mm | blank points | ink points | blank share"); [print("%5.2f..%5.2f %7d %7d  %.2f" % (E[u], E[u + 1], N[0, u], N[1, u], N[0, u] / max(N[:, u].sum(), 1))) for u in range(len(E) - 1)]
