"""lab3dcheck.py ZONE|CANVASDIR ... [--edge CT.zarr/LEVEL] -- ROWS.parquet: the canvases against labels that were drawn in the volume itself (the team's stos scribbles): how far, along the outward normal
from the face labels3d.py uses, the scribbles' ink points lie (median and quartiles, voxels), and which share of the ink and blank points on vouched pixels falls in paint. --edge: only at the cells whose face tools/edge.py adds"""
import os, sys
import numpy as np, pyarrow.parquet as pq
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d
EDGE = sys.argv.pop(sys.argv.index("--edge") + 1) if "--edge" in sys.argv else None; sys.argv = [v for v in sys.argv if v != "--edge"]
i = sys.argv.index("--"); t = pq.read_table(sys.argv[i + 1]); G = np.array(t["grown"].to_pylist()); lb = np.array(t["label"].to_pylist()); c = t["points_zyx"].combine_chunks(); o = c.offsets.to_numpy(); P = c.values.values.to_numpy().reshape(-1, 3); r = np.repeat(np.arange(len(lb)), np.diff(o))
for d in [d for z in sys.argv[1:i] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
    c = hlabels.Canvas(d)
    if c.side not in (1, -1): continue
    g = labels3d.face(c, False)
    if EDGE: import edge; g0 = np.isfinite(g); g = edge.fill(c, g * c.side, EDGE) * c.side; g[g0] = np.nan   # the added cells alone
    y, x = np.mgrid[0:c.ink.shape[0]:4, 0:c.ink.shape[1]:4]; y, x = y.ravel(), x.ravel(); q = labels3d.up(c.a, y * c.s, x * c.s); ok = np.isfinite(q).all(-1); y, x, q = y[ok], x[ok], q[ok]; n = labels3d.up(c.normals(), y * c.s, x * c.s) * c.side
    f = g[np.minimum(y // 4, g.shape[0] - 1), np.minimum(x // 4, g.shape[1] - 1)] * c.side
    s = (P + .5) / c.q - .5; w = ((s > q.min(0) - 12) & (s < q.max(0) + 12)).all(-1)
    if w.sum() < 20: continue
    s, l, gr = s[w], lb[r[w]], G[r[w]]; dd, j = cKDTree(q).query(s, distance_upper_bound=12); k = np.isfinite(dd); s, l, gr, j = s[k], l[k], gr[k], j[k]; h = ((s - q[j]) * n[j]).sum(-1); v = s - q[j] - h[:, None] * n[j]; k = np.linalg.norm(v, axis=-1) < 4; h, l, gr, j = h[k], l[k], gr[k], j[k]
    e = h - f[j]; V, I = (c.vou | c.ink)[y[j], x[j]], c.ink[y[j], x[j]]
    for nm, m in (("ink drawn", (l == "ink") & ~gr), ("ink grown", (l == "ink") & gr), ("no_ink", (l == "no_ink"))):
        z = e[m & np.isfinite(e)]; b = m & V & (np.abs(e) < 3)
        if len(z) > 10: print(c.zone, c.name, nm, len(z), "from the mesh", np.percentile(h[m], [25, 50, 75]).round(1), "from the face", np.percentile(z, [5, 25, 50, 75, 95]).round(1), "on vouched pixels", int(b.sum()), "in paint %.2f" % (I[b].mean() if b.any() else np.nan))
