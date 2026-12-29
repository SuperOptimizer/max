"""tiesolve.py make J K PUBDIR OUT | read J K PUBDIR OUT BASE.n TIED.n: what gives way when published sheets are held to one number? (docs/wsm.md, "What does the true count cost?") A look into the solve, never a way to a surface.
make: OUT/K.g = J/K.g with links of weight HOLD (1e4) between neighbouring patches that lie on one published sheet of half A (by lot, seed 1229; g137-s137 in neither half); OUT/K.ties.npz: patches on each sheet
read: the turns off along the sheets of both halves with and without; the links that give way and those that are mended, by kind, and what sets them apart from the rest"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
AV = sys.argv; W, JD, K, PUB, OUT = AV[1], AV[2], int(AV[3]), AV[4], AV[5]; sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J; sys.argv = ["eye.py"]; import eye as Y; say = J.say
n, c0, E, SL = J.graph(JD, K); z = np.load(f"{JD}/{K}.geo.npz"); C, V = z["c"].astype("f8"), z["v"].astype("f8"); L = np.linalg.norm(V, axis=1); V /= np.maximum(L, 1e-9)[:, None]; F = z["faces"]
def on(q):   # patches on a published sheet
    try: p, nn = Y.mesh(PUB, q)
    except Exception: return q, np.zeros(0, int)
    g = (p[:, 0] > ZL[0] - 20) & (p[:, 0] < ZL[1] + 20); p, nn = p[g], nn[g]
    if len(p) < 4000: return q, np.zeros(0, int)
    lo, hi = p.min(0) - 3, p.max(0) + 3; i = np.nonzero(((C >= lo) & (C <= hi)).all(1) & (F >= 40))[0]; s, nj = Y.off(cKDTree(p), nn, C[i]); return q, i[(abs(s) < 2) & (abs((nj * V[i]).sum(1)) > .85)]
ZL = np.quantile(C[F > 0, 0], [.001, .999])
if W == "make":
    os.makedirs(OUT, exist_ok=True); N = sorted(f[:-6] for f in os.listdir(PUB) if f.endswith(".x.tif"))
    with Pool(12) as p: R = [r for r in p.imap(on, N, 4) if len(r[1]) >= 60]
    names = np.array([r[0] for r in R]); half = np.random.default_rng(1229).integers(0, 2, len(N)); half = np.array([-1 if q.endswith("g137-s137") else half[N.index(q)] for q in names]); T = []
    for j, (q, i) in enumerate(R):
        x = cKDTree(C[i]).query_pairs(26, output_type="ndarray"); a, b = i[x[:, 0]], i[x[:, 1]]; g = abs(SL[a].astype(int) - SL[b]) < 1024; T.append(np.c_[a[g], b[g], np.full(g.sum(), j)])
    T = np.concatenate(T); np.savez_compressed(f"{OUT}/{K}.ties.npz", names=names, half=half, pairs=T.astype("i4"), i=np.concatenate([r[1] for r in R]).astype("i4"), sheet=np.repeat(np.arange(len(R)), [len(r[1]) for r in R]).astype("i4")); g = half[T[:, 2]] == 0; a, b = T[g, 0], T[g, 1]; e = np.zeros(g.sum(), E.dtype); e["a"], e["b"], e["w"] = np.minimum(a, b), np.maximum(a, b), float(os.environ.get("HOLD", 1e4))
    if "NOG" in os.environ: say(f"slab {K}: {len(R)} sheets"); sys.exit()
    with open(f"{OUT}/{K}.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(E) + len(e))); c0.tofile(f); E.tofile(f); e.tofile(f)
    say(f"slab {K}: {len(R)} sheets, {(half == 0).sum()} held, {(half == 1).sum()} to judge by; {len(e)} links added")
else:
    z = np.load(f"{OUT}/{K}.ties.npz"); T, half, i, sh = z["pairs"], z["half"], z["i"], z["sheet"]; B, D = (np.fromfile(f, "i4") for f in AV[6:8]); m = len(half); key = i.astype("i8") * m + sh; o = np.argsort(key); at = lambda p, s: o[np.searchsorted(key[o], p.astype("i8") * m + s)]; _, cc = connected_components(coo_matrix((np.ones(len(T), "i1"), (at(T[:, 0], T[:, 2]), at(T[:, 1], T[:, 2]))), (len(i), len(i))), False); w = F[i].astype("f8")
    def off(v):   # share of each sheet's faces not at the commonest number of its piece
        q = v[i]; u, x = np.unique(cc.astype("i8") * 100000 + q + 50000, return_inverse=True); s = np.bincount(x, w); best = np.zeros(cc.max() + 1); np.maximum.at(best, u // 100000, s); return np.array([w[sh == k].sum() - best[np.unique(cc[sh == k])].sum() for k in range(m)])
    a, b = off(B), off(D); t = np.bincount(sh, w, m); rng = np.random.default_rng(0)
    for nm, h in (("held", 0), ("to judge by", 1), ("g137-s137", -1)):
        g = np.nonzero(half == h)[0]
        if len(g): d = [(b[r] - a[r]).sum() / t[r].sum() for r in rng.choice(g, (2000, len(g)))]; print(f"slab {K}, sheets {nm}: {len(g)}, {t[g].sum() * 3.506e-6:.0f} cm2; off {a[g].sum() / t[g].sum():.4f} as it is, {b[g].sum() / t[g].sum():.4f} with the hold, difference {(b[g] - a[g]).sum() / t[g].sum():+.4f} +- {np.std(d):.4f}")
    ea, eb, k, wt = E["a"], E["b"], E["k"], E["w"].astype("f8"); r0, r1 = B[eb] - B[ea] - k, D[eb] - D[ea] - k; al = k == 0; print(f"cost of the vote's links: {(wt * abs(r0)).sum():.0f} as it is, {(wt * abs(r1)).sum():.0f} with the hold ({((wt * abs(r1)).sum() / (wt * abs(r0)).sum() - 1):+.4f})")
    nb, md = (r0 == 0) & (r1 != 0), (r0 != 0) & (r1 == 0)
    for nm, g in (("along a sheet", al), ("across", ~al)): print(f"  {nm}: give way {wt[nb & g].sum():.0f}, mended {wt[md & g].sum():.0f}, broken in both {wt[g & (r0 != 0) & (r1 != 0)].sum():.0f}")
    # what sets the links across that give way apart: how far the two sheets lie from each other, in the usual distance hereabouts
    x = np.nonzero(~al & (abs(k) == 1) & (wt >= 3) & (F[ea] >= 60) & (F[eb] >= 60))[0]; v = V[ea[x]] + V[eb[x]] * np.sign((V[ea[x]] * V[eb[x]]).sum(1))[:, None]; v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]; d = abs(((C[eb[x]] - C[ea[x]]) * v).sum(1)); mid = (C[ea[x]] + C[eb[x]]) / 2; g = np.floor(mid / 64).astype("i8"); _, g = np.unique((g[:, 0] * 4096 + g[:, 1]) * 4096 + g[:, 2], return_inverse=True); q = np.lexsort((d, g)); n_ = np.bincount(g); st = np.r_[0, np.cumsum(n_)[:-1]]; med = d[q][st + n_ // 2]; rel = d / np.maximum(med[g], .5); ed = [0, .4, .6, .8, 1.2, 1.5, 1.8, 2.2, 9]; print("  links across by distance of the two sheets over the usual one in 1.2 mm: share of the weight | broken as it is | give way with the hold")
    for u0, u1 in zip(ed, ed[1:]): h = x[(rel >= u0) & (rel < u1)]; print(f"    {u0:.1f} - {u1:.1f}: {wt[h].sum() / wt[x].sum():.3f} | {(wt[h] * (r0[h] != 0)).sum() / max(wt[h].sum(), 1):.4f} | {(wt[h] * nb[h]).sum() / max(wt[h].sum(), 1):.4f}")
    np.savez_compressed(f"{OUT}/{K}.gave.npz", e=np.nonzero(nb & (wt >= 3))[0], mended=np.nonzero(md & (wt >= 3))[0], x=x, rel=rel.astype("f4"), d=d.astype("f4"))
