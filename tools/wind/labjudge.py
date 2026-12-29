"""labjudge.py D SOURCE..: do a source's labels count as the judge counts (docs/wind.md, "Do the labels count as they should?")? D/judge: the answers of v3 and of nets beside them. The judge's points (fibre traces) in its boxes, each given the turn of the labelled surface it lies on; then the trace's two ends must bear the same turn"""
import sys, os, json, numpy as np
D = sys.argv[1]
import stream as S
from scipy.spatial import cKDTree
S.joinmaps(S.MAPS, json.load(open(D + "/maps.json")) if os.path.exists(D + "/maps.json") else {})
Z = dict(np.load("ways-vct.npz")); P = Z["P"].astype(float).reshape(-1, 6, 3); box = Z["box"]
V = {k: np.load(f"{D}/judge/{k}-vct.npy") for k in ("v3", "w58-512", "h30-512") if os.path.exists(f"{D}/judge/{k}-vct.npy")}
for src in sys.argv[2:]:
    s = S.Src(D, src); sc = s.S["scroll"]
    for b in np.unique(box):
        if not str(Z["name"][b]).startswith(sc + "_"): continue
        v = next(x for x in s.S["scans"]); a = Z["at"][b].astype(float); scan = str(Z["scan"][b]); A = s.map(v); assert v["scan"].split("-")[0] in scan, (v["scan"], scan)
        L, on = s.surfaces(a, 1., A, 384, 0); w = np.flatnonzero(box == b)
        if not L: print(src, Z["name"][b], "no surface of ours in this box; box at", a.astype(int)); continue
        q = np.concatenate([l[0].reshape(-1, 5) for l in L]); q = q[np.isfinite(q[:, :4]).all(1) & (q[:, 4] > 0)]; 
        if not len(q): print(src, Z["name"][b], "surfaces, but none trusted"); continue
        T = cKDTree(q[:, :3]); p = P[w].reshape(-1, 3); d, i = T.query(p); t = q[i, 3].round().reshape(-1, 6); d = d.reshape(-1, 6)
        for r in (4., 8., 12.):
            ok = (d < r); st = t[:, [1, 3, 5]] - t[:, [0, 2, 4]]; k = ok[:, :4].all(1); bad = (st[:, 0] != 0) & (np.sign(st[:, 0]) == np.sign(st[:, 1])) & (st[:, 1] != 0)
            print(src, Z["name"][b], f"within {r:.0f} voxels: {k.sum()} of {len(w)} pairs with both traces on labelled papyrus; labels slip on both {100 * bad[k].mean() if k.any() else 0:.1f} %; one trace slips {100 * (st[k, :2] != 0).mean() if k.any() else 0:.1f} %; middle distance {np.median(d):.1f}", {n: f"{100 * np.mean((np.abs(x[w][k, 0]) > .5) & (np.abs(x[w][k, 1]) > .5)):.1f}" for n, x in V.items()} if k.any() else "", flush=True)
