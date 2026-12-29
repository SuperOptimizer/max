"""cutwhere.py J KLO KHI NAME=U.n ...: where a joint count (units.py) lets links of the net go unmet: share of the links' weight, for links that cross a face of the 512-voxel cubes in z, y, x and for links across planes 200 voxels beside them; and how much of the weight that every solve of the slabs meets is given up"""
import sys, os, numpy as np
LK = [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]; J, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); us = {a.split("=")[0]: np.fromfile(a.split("=")[1], "i4") for a in sys.argv[4:]}; at = 0; N = {u: np.zeros((9, 2)) for u in us}; P = {u: {} for u in us}
def sols(k, n):
    r = [np.fromfile(f"{J}/{k}.n", "i4")]
    for j in (k, k - 1, k + 1):
        f = f"{J}/{j}.num.npz"
        if os.path.exists(f):
            z = np.load(f); s = z["slabs"].tolist()
            if k in s: i = s.index(k); r.append(z["num"][z["at"][i]:z["at"][i + 1]])
    return r
for k in range(lo, hi + 1):
    f = open(f"{J}/{k}.g", "rb"); n, m = map(int, f.readline().split()[1:]); np.fromfile(f, "i4", n); L = np.fromfile(f, LK, m); g = np.load(f"{J}/{k}.geo.npz"); q = np.full((n, 3), np.nan, "f4"); q[:len(g["c"])] = g["c"] * 2; q[:len(g["c"])][g["faces"] == 0] = np.nan; a, b, w = L["a"], L["b"], L["w"].astype("f8"); ok = np.isfinite(q[a, 0]) & np.isfinite(q[b, 0]); ag = np.ones(m, bool)
    for r in sols(k, n): ag &= r[b] - r[a] == L["k"]
    X = [np.floor((q[a, d] + o) / 512) != np.floor((q[b, d] + o) / 512) for o in (0, 200) for d in range(3)]
    for u, c in us.items():
        bad = c[at:at + n][b] - c[at:at + n][a] != L["k"]
        for i, x in enumerate(X): x = x & ok; N[u][i] += (w * (x & bad)).sum(), (w * x).sum()
        N[u][6] += (w * bad).sum(), w.sum(); N[u][7] += (w * (bad & ag)).sum(), (w * ag).sum(); N[u][8] += (w * (bad & ~ag)).sum(), (w * ~ag).sum()
        z = X[0] & ok; p = (np.maximum(q[a, 0], q[b, 0])[z] // 512).astype(int)
        for v in np.unique(p): s = p == v; t = P[u].setdefault(int(v) * 512, [0., 0.]); t[0] += (w[z][s] * bad[z][s]).sum(); t[1] += w[z][s].sum()
    at += n
for u, r in N.items(): print(u, "unmet share:", ", ".join(f"{nm} {v[0] / max(v[1], 1):.4f}" for nm, v in zip(("cube faces z", "y", "x", "beside them z", "y", "x", "all links", "links all solves meet", "the rest"), r))); print("   by z of the face:", " ".join(f"{z}: {v[0] / max(v[1], 1):.3f}" for z, v in sorted(P[u].items())))
