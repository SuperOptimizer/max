"""linktruth.py J OUT K0 K1 [PAPER.npz]: single links of the vote against published sheets (docs/wsm.md, "Is the count across the stack wrong?")
A link whose two patches lie on pieces of published sheets (paircount.py, PIECES=1: OUT-pieces, OUT-pairs) has a true step: 0 within a piece, between two pieces the commonest count of the pair where at least 15 places give it and .7 of them agree. Pieces of half A (by lot over the sheets, seed 1229: both of a pair in A) to choose by; half B to judge by.
Prints what the links say against that, by kind, weight and the distance of the two sheets over the usual one in 1.2 mm; OUT-links.npz: every such link"""
import sys, os, numpy as np
AV = sys.argv; JD, OUT, K0, K1 = AV[1], AV[2], int(AV[3]), int(AV[4]); sys.argv = ["joinslabs.py", ""]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J
z = np.load(OUT + "-pairs.npz"); A, nm = z["A"], z["names"]; ix = {q: i for i, q in enumerate(nm)}; X = A[(A[:, 1] != A[:, 2]) & np.isfinite(A[:, 6])]; key = (X[:, 1] * 100000 + X[:, 2]).astype("i8"); o = np.argsort(key, kind="stable"); u, st, ct = np.unique(key[o], return_index=True, return_counts=True); mode = {}
for k_, s, c in zip(u, st, ct):
    if c < 15: continue
    v, m = np.unique(X[o[s:s + c], 6], return_counts=True); b = m.argmax()
    if m[b] >= .7 * c and v[b] != 0: mode[int(k_)] = int(abs(v[b]))
sheets = sorted({q.split("/")[0] for q in nm}); N = sorted(f[:-6] for f in os.listdir("pub") if f.endswith(".x.tif")); lot = dict(zip(N, np.random.default_rng(1229).integers(0, 2, len(N)))); half = np.array([lot[q.split("/")[0]] for q in nm]); print(f"{len(mode)} pairs with a true step; {len(sheets)} sheets"); R = []
for k in range(K0, K1 + 1):
    n, _, E, SL = J.graph(JD, k); g = np.load(f"{JD}/{k}.geo.npz"); C, V, F = g["c"].astype("f8"), g["v"].astype("f8"), g["faces"]; V /= np.maximum(np.linalg.norm(V, axis=1), 1e-9)[:, None]; p = np.load(f"{OUT}-pieces{k}.npz"); on = np.full(n, -1); on[p["i"]] = np.array([ix[q] for q in p["names"]])[p["own"]]; a, b, s, w = E["a"], E["b"], E["k"], E["w"]; a0, b0 = np.minimum(on[a], on[b]), np.maximum(on[a], on[b])
    x = np.nonzero((abs(s) == 1) & (w >= 3))[0]; x = x[(F[a[x]] >= 60) & (F[b[x]] >= 60)]; v = V[a[x]] + V[b[x]] * np.sign((V[a[x]] * V[b[x]]).sum(1))[:, None]; v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]; d = abs(((C[b[x]] - C[a[x]]) * v).sum(1)); q = np.floor((C[a[x]] + C[b[x]]) / 128).astype("i8"); _, q = np.unique((q[:, 0] * 4096 + q[:, 1]) * 4096 + q[:, 2], return_inverse=True); r = np.lexsort((d, q)); c = np.bincount(q); med = d[r][np.r_[0, np.cumsum(c)[:-1]] + c // 2]; dist, rel = np.full(len(E), np.nan), np.full(len(E), np.nan); dist[x], rel[x] = d, d / np.maximum(med[q], .5)
    i = np.nonzero((a0 >= 0) & (w >= 1))[0]; t = np.array([0 if e == f else mode.get(int(e) * 100000 + int(f), -1) for e, f in zip(a0[i], b0[i])]); i, t = i[t >= 0], t[t >= 0]; h = np.where(half[a0[i]] == half[b0[i]], half[a0[i]], 2); R.append(np.c_[np.full(len(i), k), i, abs(s[i]), t, w[i], h, dist[i], rel[i], (C[a[i]] + C[b[i]]) / 2, a[i], b[i]])
R = np.concatenate(R); np.savez_compressed(OUT + "-links.npz", R=R)
for nm_, h in (("half A", R[:, 5] == 0), ("half B", R[:, 5] == 1)):
    for s in (0, 1):
        g = h & (R[:, 2] == s); w = R[g, 4]; t = np.minimum(R[g, 3], 3); print(f"{nm_}, links that say {s}: {g.sum()}, weight {w.sum():.0f}; true step 0, 1, 2, 3 and over, by weight:", [round(float(w[t == q].sum() / w.sum()), 4) for q in range(4)], "by number:", [round(float((t == q).mean()), 4) for q in range(4)])
g = (R[:, 5] == 0) & (R[:, 2] == 1) & np.isfinite(R[:, 7]); w, t, r, d = R[g, 4], R[g, 3], R[g, 7], R[g, 6]; print("half A, links that say 1, by distance over the usual: number | true 0 | true 1 | true 2 and over")
for u0, u1 in ((0, .4), (.4, .6), (.6, .8), (.8, 1.2), (1.2, 1.5), (1.5, 1.8), (1.8, 2.2), (2.2, 9)): q = (r >= u0) & (r < u1); print(f"  {u0} - {u1}: {q.sum()} | " + (" | ".join(f"{np.average(y[q], weights=w[q]):.4f}" for y in (t == 0, t == 1, t > 1)) if q.any() else ""))
print("the same by weight of the link")
for u0, u1 in ((3, 6), (6, 12), (12, 25), (25, 50), (50, 1e9)): q = (w >= u0) & (w < u1); print(f"  {u0} - {u1}: {q.sum()} | " + (" | ".join(f"{y[q].mean():.4f}" for y in (t == 0, t == 1, t > 1)) if q.any() else ""))
