"""sectwall.py J NAME=NUM.n:K,K,.. ..: do the walls of a solve (links along a sheet that it breaks) stand at the borders of its working sectors? (docs/wsm.md, "Walls and open faces")
The solver works in sectors of angle, 8, 32 and 128 of them and each time half a sector on, so its borders are the multiples of 256, 64 and 16 of the 4,096 places round the centre line. For links without a step: the share of weight broken among those that go over a border, against those over the same number of lines moved by half the distance; and over every line apart, how many lie as high as the borders. NEAR=z,y,x,rz,ry,rx (cells; more with ;): the broken links there and their distance to the borders"""
import sys, os, numpy as np
sys.argv, AV = ["joinslabs.py", ""], sys.argv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import joinslabs as J
D = AV[1]; NEAR = [tuple(map(float, q.split(","))) for q in os.environ.get("NEAR", "").split(";") if q]
for a in AV[2:]:
    nm, r = a.split("=", 1); f, ks = r.rsplit(":", 1); c = np.fromfile(f, "i4"); at = 0; M = np.zeros(4097); W = np.zeros(4097); near = [[] for _ in NEAR]
    for k in map(int, ks.split(",")):
        n, _, E, S = J.graph(D, k); cc = c[at:at + n]; at += n; e = E[E["k"] == 0]; s, t = S[e["a"]], S[e["b"]]; lo, hi = np.minimum(s, t), np.maximum(s, t); g = hi - lo < 200; e, lo, hi = e[g], lo[g], hi[g]; w = e["w"].astype("f8"); bad = cc[e["a"]] != cc[e["b"]]
        for q, v in ((W, w), (M, w * bad)): np.add.at(q, lo + 1, v); np.add.at(q, hi + 1, -v)   # line i lies between places i - 1 and i
        if NEAR:
            x = np.load(f"{D}/{k}.geo.npz")["c"]
            for i, p in enumerate(NEAR):
                m = np.nonzero(bad)[0]; X = (x[e["a"][m]] + x[e["b"][m]]) / 2; h = (abs(X - p[:3]) <= p[3:]).all(1); m = m[h]; near[i].append(np.c_[lo[m], hi[m], w[m], X[h]])
    assert at == len(c), (at, len(c)); W, M = np.cumsum(W)[:4096], np.cumsum(M)[:4096]; R = M / np.maximum(W, 1); print(f"{nm}: links along a sheet, share of weight broken {M.sum() / W.sum():.4f}")
    for P in (256, 64, 16):
        sh = np.array([M[i::P].sum() / W[i::P].sum() for i in range(P)]); rg = np.random.default_rng(0); q = np.arange(0, 4096, P); d = [M[(q[b] + 0) % 4096].sum() / W[q[b]].sum() - M[(q[b] + P // 2) % 4096].sum() / W[(q[b] + P // 2) % 4096].sum() for b in rg.integers(0, len(q), (1000, len(q)))]
        print(f"  borders each {P} places ({4096 // P} of them): {sh[0]:.4f} at them, {sh[P // 2]:.4f} half a distance on, difference {sh[0] - sh[P // 2]:+.4f} +- {np.std(d):.4f}; of {P} positions {int((sh > sh[0]).sum())} lie higher; the highest {sh.max():.4f} at {int(sh.argmax())}")
    for i, p in enumerate(NEAR):
        z = np.concatenate(near[i])
        if len(z): m = np.average((z[:, 0] + z[:, 1]) / 2, weights=z[:, 2]); print(f"  near {p[:3]}: {len(z)} broken links, weight {z[:, 2].sum():.0f}, over places {np.quantile(z[:, 0], .1):.0f} .. {np.quantile(z[:, 1], .9):.0f}, middle {m:.0f}: from the nearest border of 256 / 64 / 16: {(m + 128) % 256 - 128:.0f} / {(m + 32) % 64 - 32:.0f} / {(m + 8) % 16 - 8:.0f}; middle z y x {np.round(np.average(z[:, 3:], axis=0, weights=z[:, 2]))}")
