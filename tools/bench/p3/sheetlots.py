"""sheetlots.py PUBDIR OUT.npz [SEED]: which published sheets are the same papyrus found twice? (docs/wsm.md, "Held by published sheets") Two sheets of which 400 mesh places (2.5 cells apart, about ten patches) lie within 2 cells of each other and parallel are one lot. Lots are dealt into ten folds. fold -1: g137-s137 and every sheet that shares papyrus with it by the same measure at 40 places: never held, never judged."""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
AV = sys.argv; PUB, OUT = AV[1:3]; SEED = int(AV[3]) if len(AV) > 3 else 1232; sys.argv = ["eye.py"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eye as Y
N = sorted(f[:-6] for f in os.listdir(PUB) if f.endswith(".x.tif"))
def get(q): p, n = Y.mesh(PUB, q); return p.astype("f4"), n.astype("f4")
def one(i):
    p, n = M[i]; r = []
    for j in range(i):
        a, b = M[j]
        if (LO[i] > HI[j] + 3).any() or (LO[j] > HI[i] + 3).any(): continue
        w = ((p >= LO[j] - 3) & (p <= HI[j] + 3)).all(1)
        if w.sum() < 40: continue
        d, k = TR[j].query(p[w], distance_upper_bound=3.5); f = np.isfinite(d); e = p[w][f] - a[k[f]]; s = abs((e * b[k[f]]).sum(1)); c = int(((s < 2) & (abs((n[w][f] * b[k[f]]).sum(1)) > .85)).sum())
        if c >= 40: r.append((i, j, c))
    return r
if __name__ == "__main__":
    with Pool(12) as p: M = p.map(get, N, 4)
    LO, HI = np.array([m[0].min(0) for m in M]), np.array([m[0].max(0) for m in M]); TR = [cKDTree(m[0]) for m in M]
    with Pool(24) as p: R = np.array([x for r in p.imap_unordered(one, range(len(N)), 2) for x in r])
    g = R[:, 2] >= 400; _, lot = connected_components(coo_matrix((np.ones(g.sum()), (R[g, 0], R[g, 1])), (len(N), len(N))), False); q = N.index("paris3-g137-s137"); out = np.zeros(len(N), bool); out[q] = True; out[R[R[:, 0] == q, 1]] = True; out[R[R[:, 1] == q, 0]] = True; u = np.unique(lot); f = np.random.default_rng(SEED).permutation(len(u)) % 10; fold = np.where(out, -1, f[lot]); a = np.array([len(m[0]) for m in M]) * 1.44e-5 * 160
    np.savez_compressed(OUT, names=np.array(N), lot=lot, fold=fold, points=np.array([len(m[0]) for m in M]), pairs=R); s = np.sort(np.bincount(lot))[::-1]; print(f"{len(N)} sheets, {len(u)} lots, the largest {s[:8].tolist()}; never held: {[N[i] for i in np.nonzero(out)[0]]}"); print("share of the area in folds:", {int(k): round(float(np.array([len(m[0]) for m in M])[fold == k].sum() / sum(len(m[0]) for m in M)), 3) for k in np.unique(fold)})
