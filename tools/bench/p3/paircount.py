"""paircount.py J PUBDIR OUT K0 K1 [NP]: the net's count across the stack, judged by pairs of published sheets (docs/wsm.md, "Is the count across the stack wrong?")
Two published sheets that run side by side have the same number of turns between them all the way. At places on the one, the nearest place of the other along the normal (up to 100 cells, 1.9 mm): the count from the one patch to the other over the vote's links in a tube of 1 mm round the way, by the way whose weakest link is the strongest. The commonest count of a pair is taken for the true one. And along one sheet: the count between two of its patches 1 mm apart, the same way, true: 0.
PIECES=1: only pieces of a published sheet that the vote's own links along a sheet hang together, each piece for itself: there two sources say that it is one sheet, so a count that changes between two such pieces is the count across, and not a step of the published mesh.
Prints how often the count is off, a sheet of distance and a mm of way, by the usual spacing there; OUT-pairs.npz"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order, connected_components
AV = sys.argv; JD, PUB, OUT, K0, K1 = AV[1], AV[2], AV[3], int(AV[4]), int(AV[5]); NP = int(AV[6]) if len(AV) > 6 else 6; sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J; sys.argv = ["eye.py"]; import eye as Y
RAD = 28
def slab(k):
    n, _, E, SL = J.graph(JD, k); z = np.load(f"{JD}/{k}.geo.npz"); C, V, F = z["c"].astype("f8"), z["v"].astype("f8"), z["faces"]; V /= np.maximum(np.linalg.norm(V, axis=1), 1e-9)[:, None]; zl = np.quantile(C[F > 0, 0], [.001, .999]); E = E[E["w"] >= np.where(E["k"] == 0, 10, 3)]; f = np.r_[E["a"], E["b"]]; t = np.r_[E["b"], E["a"]]; kk = np.r_[E["k"], -E["k"]]; w = np.r_[E["w"], E["w"]]; o = np.argsort(f, kind="stable"); f, t, kk, w = f[o], t[o], kk[o], w[o].astype("f8"); w = np.where(kk == 0, w, w * 10); pt = np.searchsorted(f, np.arange(n + 1)); S = {}; CV = []
    for q in sorted(x[:-6] for x in os.listdir(PUB) if x.endswith(".x.tif")):
        if q.endswith("g137-s137"): continue
        p, nn = Y.mesh(PUB, q); g = (p[:, 0] > zl[0] + 10) & (p[:, 0] < zl[1] - 10); p, nn = p[g], nn[g]
        if len(p) < 4000: continue
        i = np.nonzero(((C >= p.min(0) - 3) & (C <= p.max(0) + 3)).all(1) & (F >= 60))[0]; s, nj = Y.off(cKDTree(p), nn, C[i]); i = i[(abs(s) < 2) & (abs((nj * V[i]).sum(1)) > .85)]
        if os.environ.get("PIECES") and len(i) >= 60:
            m = np.full(n, -1); m[i] = np.arange(len(i)); g = (kk == 0) & (m[f] >= 0) & (m[t] >= 0); nc, l = connected_components(coo_matrix((np.ones(g.sum(), "i1"), (m[f[g]], m[t[g]])), (len(i), len(i))), False); u, c = np.unique(l, return_counts=True); CV.append((c.max() / len(i), len(i))); [S.__setitem__(f"{q}/{k}/{j}", i[l == j]) for j in u[c >= 60]]
        elif len(i) >= 60: S[q] = i
    if CV: x = np.array(CV); print(f'slab {k}: {len(x)} sheets; the largest piece hung together by links along it holds {np.average(x[:, 0], weights=x[:, 1]):.3f} of a sheet; {len(S)} pieces', flush=True)
    ok = np.nonzero(F > 0)[0]; TR = cKDTree(C[ok]); names = list(S); own = np.concatenate([np.full(len(S[q]), j) for j, q in enumerate(names)]); allp = np.concatenate([S[q] for q in names]); TP = cKDTree(C[allp])
    if os.environ.get("PIECES"): np.savez_compressed(f"{OUT}-pieces{k}.npz", names=np.array(names), i=allp.astype("i4"), own=own.astype("i4"))
    if os.environ.get("PIECES") == "only": return names, np.zeros((0, 11))
    rng = np.random.default_rng(1230); out = []
    def count(p, q):   # numbers of q less p by the strongest way in the tube, and its weakest link
        a, b = C[p], C[q]; m = (a + b) / 2; d = b - a; L = np.linalg.norm(d); d = d / L; c = ok[TR.query_ball_point(m, L / 2 + RAD)]; x = C[c] - a; h = x @ d; lat = np.linalg.norm(x - h[:, None] * d, axis=1); c = c[(lat < RAD) & (h > -RAD) & (h < L + RAD)]; c = np.union1d(c, [p, q]); r = [slice(pt[u], pt[u + 1]) for u in c]; ff = np.concatenate([np.full(s.stop - s.start, i) for i, s in enumerate(r)]); tt = np.concatenate([t[s] for s in r]); K = np.concatenate([kk[s] for s in r]); W = np.concatenate([w[s] for s in r]); j = np.searchsorted(c, tt); g = (j < len(c)); g[g] &= c[j[g]] == tt[g]; ff, j, K, W = ff[g], j[g], K[g], W[g]
        if not len(ff): return None
        T = minimum_spanning_tree(coo_matrix((1 / W, (ff, j)), (len(c), len(c))).tocsr()); P0, Q0 = np.searchsorted(c, p), np.searchsorted(c, q); od, pr = breadth_first_order(T, P0, directed=False)
        if pr[Q0] < 0: return None
        D = {}
        for u, v, k_, w_ in zip(ff.tolist(), j.tolist(), K.tolist(), W.tolist()):
            if w_ > D.get((u, v), (0, 0))[1]: D[(u, v)] = (k_, w_)
        s, wk, u = 0, 1e9, Q0
        while u != P0: k_, w_ = D[(pr[u], u)]; s += k_; wk = min(wk, w_); u = pr[u]
        return s, wk
    for j, q in enumerate(names):
        i = S[q]; i = i[rng.permutation(len(i))[:int(os.environ.get('PLACES', 150))]]
        for p in i:
            if abs(SL[p] - 2048) > 1900: continue   # near the seam behind the centre line
            c = np.array(TP.query_ball_point(C[p], 105)); x = C[allp[c]] - C[p]; h = x @ V[p]; lat = np.linalg.norm(x - h[:, None] * V[p], axis=1)
            for o_ in np.unique(own[c]):
                g = (own[c] == o_) & (lat < 12) & (abs(h) > 4) if o_ != j else (own[c] == j) & (abs(np.linalg.norm(x, axis=1) - 53) < 6)
                if (o_ == j or o_ > j) and g.any():
                    b = c[g][lat[g].argmin()] if o_ != j else rng.choice(c[g]); r = count(p, allp[b]); out.append((k, j, o_, p, allp[b], abs((C[allp[b]] - C[p]) @ V[p]), np.nan if r is None else r[0] * (1 if (C[allp[b]] - C[p]) @ V[p] > 0 or o_ == j else -1), 0 if r is None else r[1]) + tuple(C[p]))
    return names, np.array(out)
if __name__ == "__main__":
    with Pool(NP) as p: R = p.map(slab, range(K0, K1 + 1), 1)
    nm = sorted({q for r in R for q in r[0]}); A = []
    for names, a in R: ix = np.array([nm.index(q) for q in names]); a[:, 1], a[:, 2] = ix[a[:, 1].astype(int)], ix[a[:, 2].astype(int)]; A.append(a)
    if os.environ.get("PIECES") == "only": sys.exit()
    A = np.concatenate(A); np.savez_compressed(OUT + "-pairs.npz", A=A, names=np.array(nm)); al = A[:, 1] == A[:, 2]; g = np.isfinite(A[:, 6]); print(f"{len(nm)} sheets; along one sheet, 1 mm: {al.sum()} places, no way {np.mean(~g[al]):.3f}, count off {np.mean(A[al & g, 6] != 0):.4f}"); X = A[~al & g]; key = X[:, 1] * 10000 + X[:, 2]; rows = []
    for u in np.unique(key):
        i = np.nonzero(key == u)[0]
        if len(i) < 15: continue
        v, c = np.unique(X[i, 6], return_counts=True); m = v[c.argmax()]
        if abs(m) < 1 or c.max() < .5 * len(i): rows.append((u, m, c.max() / len(i), len(i), i, False)); continue
        rows.append((u, m, c.max() / len(i), len(i), i, True))
    print(f"pairs of sheets with 15 places and over: {len(rows)}; without one count on half the places or with none between them {sum(not r[5] for r in rows)}"); i = np.concatenate([r[4] for r in rows if r[5]]); m = np.concatenate([np.full(len(r[4]), r[1]) for r in rows if r[5]]); e = X[i, 6] - m; sp = X[i, 5] / abs(m); am = abs(m); print(f"{len(i)} places on {sum(r[5] for r in rows)} pairs: off {np.mean(e != 0):.4f}, a sheet of distance {np.sum(e != 0) / am.sum():.4f}; too few {np.mean(e * np.sign(m) < 0):.4f}, too many {np.mean(e * np.sign(m) > 0):.4f}")
    print("by sheets between:", {int(q): (int((am == q).sum()), round(float(np.mean(e[am == q] != 0)), 3)) for q in np.unique(am)[:12]}); md = np.median(sp); print(f"spacing by the true count: middle {md:.2f} cells ({md * 18.724:.0f} um); share of places | off a sheet | too few | too many, by spacing over the middle")
    for a, b in ((0, .5), (.5, .7), (.7, .85), (.85, 1.15), (1.15, 1.4), (1.4, 2), (2, 9)): h = (sp / md >= a) & (sp / md < b); print(f"  {a} - {b}: {h.mean():.3f} | " + (f"{np.sum(e[h] != 0) / am[h].sum():.4f} | {np.sum(e[h] * np.sign(m[h]) < 0) / am[h].sum():.4f} | {np.sum(e[h] * np.sign(m[h]) > 0) / am[h].sum():.4f}" if h.any() else ""))
