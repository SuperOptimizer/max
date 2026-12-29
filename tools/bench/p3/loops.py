"""loops.py J K [K ..]: do closed ways add up to zero? Slabs numbered each alone (J/K.n), two neighbours share 64 cells of height: from a patch A along slab K to B, over into slab K + 1, back there to A: the numbers of the two solves need not agree. Share of such loops that do not close, by how far B is from A: turns apart (same side of the scroll or not), and by cm in a straight line; for all shared patches and for those trusted by both slabs' own mark (MARK dir: K.mid.npz, if there)"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
D = AV[1]; rng = np.random.default_rng(5)
for k in map(int, AV[2:]):
    z = np.load(f"{D}/{k}.npz"); n0, n1 = (np.fromfile(f"{D}/{j}.n", "i4") for j in (k, k + 1)); x = np.load(f"{D}/{k}.geo.npz")["c"]; s = np.fromfile(f"{D}/{k}.s", "i4") / 4096.; g = (z["oc"] >= 32) & (z["oa"] < len(x)); a, b = z["oa"][g], z["ob"][g]; d = n0[a] + z["ok"][g] - n1[b]; w = z["oc"][g].astype("f8"); T = n0[a] - np.where(s[a] >= .5, s[a] - 1, s[a]); X = x[a] * J.C; ok = x[a][:, 0] > 0; m = [ok]
    try: q = [np.load(f"{D}/{j}.mid.npz")["mark"] for j in (k, k + 1)]; m.append(ok & (q[0][a] <= 1e-9) & (q[1][b] <= 1e-9))
    except OSError: pass
    v, c = np.unique(d[ok], return_counts=True); print(f"slabs {k}, {k + 1}: one constant holds on {c.max() / c.sum():.3f} of the shared patches (constants {dict(zip((v - v[c.argmax()])[np.argsort(-c)[:7]].tolist(), np.round(np.sort(c)[::-1][:7] / c.sum(), 3).tolist()))})")
    for nm, u in zip(("all", "trusted"), m):
        i = np.nonzero(u)[0]; p = w[i] / w[i].sum(); A, B = (i[np.searchsorted(np.cumsum(p), rng.random(4000000))] for _ in range(2)); r = np.linalg.norm(X[A] - X[B], axis=1); t = abs(T[A] - T[B]); bad = d[A] != d[B]; f = lambda q: f"{bad[q].mean():.3f} ({q.sum()})" if q.sum() > 200 else "-"; print(f"  {nm}: not closing, by turns between A and B:", ", ".join(f"{lo:g}-{hi:g}: {f((t >= lo) & (t < hi))}" for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 40), (40, 200))))
        print("     near each other, cm:", ", ".join(f"{lo:g}-{hi:g}: {f((r >= lo) & (r < hi))}" for lo, hi in ((0, .1), (.1, .2), (.2, .4), (.4, .8), (.8, 1.6), (1.6, 3.2), (3.2, 10))))
