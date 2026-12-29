"""missv3.py J LIST COUNT.n ..: PRIVATE list of places where a strip leaves sheets out (z y x of a place, y x of its neighbour outside, how many sheets lie between by the scan). What do v3's own links say there: the cheapest way through the links near the place, from the one patch to the other, for each number of turns; the number whose way is the cheapest is v3's. And the counts' numbers. Judge only"""
import sys, os, numpy as np
sys.path.insert(0, "max/tools/bench/p3"); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
D = AV[1]; L = [l.rstrip("\n").split("\t") for l in open(AV[2]) if l[0] not in "#z"]; sl = {int(l.split()[0]): int(l.split()[1]) for l in open("slabs.txt")}; al = sorted(int(f[:-2]) for f in os.listdir(D) if f.endswith(".n") and f[:-2].lstrip("-").isdigit()); at0 = {}; n0 = 0
for k in al: at0[k] = n0; n0 += int(open(f"{D}/{k}.g", "rb").readline().split()[1])
CN = [np.memmap(f, "i4", "r") for f in AV[3:]]; assert all(len(c) == n0 for c in CN), (n0, [len(c) for c in CN]); R = int(os.environ.get("R", 48)); out = []
for z in sorted({float(l[0]) for l in L}):
    ks = [k for k in al if sl[k] - 40 <= z <= sl[k] + 784]; E, S, at, ne = J.joined(D, ks); net = J.net(E, S); G = [np.load(f"{D}/{k}.geo.npz") for k in ks]; pl = np.concatenate([at[i] + np.arange(len(g["c"])) for i, g in enumerate(G)]); C = np.concatenate([g["c"] for g in G]); fa = np.concatenate([g["faces"] for g in G]); V = np.concatenate([g["v"] for g in G]); V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)
    T = cKDTree(C); N = len(E["a"]); m = max(int(E["a"].max()), int(E["b"].max()), int(pl.max())) + 1; loc = np.full(m, -1); cnt = [np.concatenate([np.asarray(c[at0[k]:at0[k] + len(g["c"])]) for k, g in zip(ks, G)]) for c in CN]; a, b, w = E["a"], E["b"], E["w"].astype("f8"); med = np.median(w); order = None
    near = np.zeros(m, bool)
    for l in (l for l in L if float(l[0]) == z):
        A, B = (np.array([z, float(l[i]), float(l[j])]) / 2 for i, j in ((1, 2), (3, 4)))
        def patch(P):
            i = np.array(T.query_ball_point(P, 14)); i = i[fa[i] > 30] if len(i) else i
            if not len(i): return None
            h = abs(((C[i] - P) * V[i]).sum(1)); s = np.linalg.norm(C[i] - P, axis=1); i, h, s = i[h < 2.5], h[h < 2.5], s[h < 2.5]; return int(i[(h + s / 4).argmin()]) if len(i) else None
        i, j = patch(A), patch(B)
        if i is None or j is None: out.append([z, l, None]); continue
        box = np.array(T.query_ball_point((A + B) / 2, R)); near[:] = False; near[pl[box]] = True; g = np.nonzero(near[a] & near[b] & (abs(net) <= 2))[0]; u = np.unique(np.r_[pl[box]]); loc[u] = np.arange(len(u)); ia, ib, k, c = loc[a[g]], loc[b[g]], net[g].astype(int), 1 / np.maximum(w[g] / med, 1e-3) + .02; K = 9; n = len(u); r_, c_, v_ = [], [], []
        for t in range(K):
            f = (t + k >= 0) & (t + k < K); r_.append(ia[f] + n * t); c_.append(ib[f] + n * (t + k[f])); v_.append(c[f]); f = (t - k >= 0) & (t - k < K); r_.append(ib[f] + n * t); c_.append(ia[f] + n * (t - k[f])); v_.append(c[f])
        r_, c_, v_ = map(np.concatenate, (r_, c_, v_)); o = np.lexsort((v_, c_, r_)); r_, c_, v_ = r_[o], c_[o], v_[o]; f = np.r_[True, (r_[1:] != r_[:-1]) | (c_[1:] != c_[:-1])]; M = coo_matrix((v_[f], (r_[f], c_[f])), (n * K, n * K)).tocsr()
        if loc[pl[i]] < 0 or loc[pl[j]] < 0: out.append([z, l, None]); continue
        d = dijkstra(M, indices=loc[pl[i]] + n * 4)[loc[pl[j]] + n * np.arange(K)]; out.append([z, l, d, [int(x[j] - x[i]) for x in cnt]])
sgn = float(open("w/sense").read()) if os.path.exists("w/sense") else float(os.environ["SENSE"])
ok = [o for o in out if o[2] is not None and np.isfinite(o[2]).any()]; print(len(L), "places,", len(ok), "with patches at both ends and a way between them"); s0 = np.sign(np.median([o[3][0] for o in ok if o[3][0]])); W = lambda t: float(t[1][7])
for z in sorted({o[0] for o in ok}):
    for ms in (1, 2, 3):
        P = [o for o in ok if o[0] == z and (int(o[1][10]) == ms if ms < 3 else int(o[1][10]) >= 3)]
        if not P: continue
        T_ = sum(W(o) for o in P); v = [int((np.arange(9) - 4)[o[2].argmin()] * s0) for o in P]; mar = [np.sort(o[2])[1] - np.sort(o[2])[0] for o in P]
        print(f"z {z:.0f}, {ms}{'+' if ms == 3 else ''} missing, {len(P)} runs, {T_:.0f} mm: v3's turns between them (share of mm): " + " ".join(f"{t}: {sum(W(o) for o, x in zip(P, v) if x == t) / T_:.2f}" for t in range(-1, 5)) + "".join(f" | {os.path.basename(f)}: " + " ".join(f"{t}: {sum(W(o) for o in P if o[3][i] * s0 == t) / T_:.2f}" for t in range(-1, 5)) for i, f in enumerate(AV[3:])))
