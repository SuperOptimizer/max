"""dir3d.py DUMP LIST SCROLLS.txt: dirjudge.py's question where no flat strip is at hand: does the net find the label's ink where the stroke runs along the turn as well as where it runs along the scroll's axis (z)? And if it is shown the sheet lying on its side, so that axis and turn change places: does the difference turn round? Then it is the net's, not the label's. DUMP: turn24's (DUMP=), LIST: its windows.
The direction of a stroke at a cell of 9.6 um: the longest axis of the label's ink within .6 mm of it, of the same connected piece; within 30 degrees of the horizontal it runs along the turn, within 30 of z along the axis; under LONG (1.5) times as long as wide, or thicker than .15 mm across the sheet: none"""
import sys, os, json, numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from zr import read; from scipy import ndimage as nd; from scipy.spatial import cKDTree
LONG = float(os.environ.get("LONG", 1.5)); D = open(sys.argv[1], "rb"); L = [l.split() for l in open(sys.argv[2])]; S = [l.strip() for l in open(sys.argv[3])]; R = {}; rg = np.random.default_rng(0)
for l, s in zip(L, S):
    h = np.frombuffer(D.read(48), "<f8"); 
    if len(h) < 6: break
    R0 = int(h[5]); P = 4 * int(h[4]); K = int(h[4]) - 2 * R0; X = np.frombuffer(D.read(16 * K ** 3), "<f4").reshape(4, K, K, K); k9 = np.frombuffer(D.read(K ** 3), "u1").reshape(K, K, K); D.read(K ** 3); M = np.array(l[8:20], float).reshape(3, 4); e = h[3]; pt = lambda c: (h[:3] + e * (4 * (np.asarray(c, float) + R0) + 1.5 - .5 * (P - 1))) @ M[:, :3].T + M[:, 3]
    m = 65; c0 = pt([-m] * 3); c1 = pt([K + m] * 3); lo = np.maximum(np.floor(np.minimum(c0, c1)), 0).astype(int); f = os.path.join(l[7], "zarr.json"); sh = np.array(json.load(open(f))["shape"] if os.path.exists(f) else json.load(open(l[7] + "/.zarray"))["shape"]); hi = np.minimum(np.ceil(np.maximum(c0, c1)), sh).astype(int); T = np.asarray(read(l[7], *map(int, lo), *map(int, hi - lo))) > 127; lab, n = nd.label(T, np.ones((3, 3, 3)))
    q = np.argwhere(k9 > 127); r = R.setdefault(s, dict(ink=[], blank=[]))
    f = np.argwhere(k9 > 0); f = f[rg.permutation(len(f))[:20000]]; tn = cKDTree(f); n3 = [np.linalg.eigh(np.cov(f[nb].T))[1][:, 0] ** 2 for nb in tn.query_ball_point(f[:300], 25) if len(nb) > 20]; nz = int(np.argmax(np.mean(n3, 0))) if n3 else 0
    A = np.stack([X[0], X[1], X[2 if nz == 2 else 3]])   # as it is; the 16 turns with the net's axis along the scroll's; those with it along the sheet's other direction (the sheet's normal: nz)
    r["blank"].append(A[:, k9 == 1]); r["ink"].append((np.zeros((3, 0)), np.zeros(0, int)))
    if not len(q): continue
    p = np.rint(pt(q)).astype(int) - lo; ok = ((p >= 0) & (p < T.shape)).all(1); q, p = q[ok], p[ok]; g = lab[tuple(p.T)]; v = A[(slice(None), *q.T)]; kind = np.full(len(q), 4); um = 2.4 / (e * abs(np.linalg.det(M[:, :3])) ** (1 / 3))   # (um of the label's voxel)
    for i in np.unique(g[g > 0]):
        w = np.nonzero(g == i)[0]; C = np.argwhere(lab == i); C = C[rg.permutation(len(C))[:max(3000, len(C) // 12)]]; t = cKDTree(C); u = w[rg.permutation(len(w))[:400]]; kk = np.full(len(u), 4)
        for j, nb in enumerate(t.query_ball_point(p[u], 600 / um)):
            if len(nb) < 30: continue
            x = C[nb] - C[nb].mean(0); a, E = np.linalg.eigh(x.T @ x / len(nb)); a = np.sqrt(np.maximum(a, 0)) * um; d = np.degrees(np.arcsin(min(1, abs(E[0, 2])))); kk[j] = 4 if a[2] < LONG * a[1] or a[0] > 75 else 1 if d <= 30 else 2 if d >= 60 else 3
        kind[w] = kk[cKDTree(p[u]).query(p[w])[1]]
    r["ink"][-1] = (v, kind)
N = {1: "turn", 3: "slant", 2: "axis", 4: "none"}; VN = ["as it is", "16 turns upright", "16 turns tipped"]
for s, r in R.items():
    n = len(r["blank"]); W = np.array([np.bincount(rg.integers(0, n, n), minlength=n) for _ in range(400)] + [np.ones(n, int)]); B = np.concatenate(r["blank"], 1); print(f"{s}: {n} windows; ink cells " + ", ".join(f"{N[k]} {sum((x[1] == k).sum() for x in r['ink'])} in {sum((x[1] == k).sum() > 100 for x in r['ink'])} windows" for k in N) + f"; blank {B.shape[1]}")
    for f in (.05, .1):
        Q = []
        for w in range(3):
            th = np.quantile(B[w], 1 - f); H = {k: (np.array([(x[0][w][x[1] == k] > th).sum() for x in r["ink"]]), np.array([(x[1] == k).sum() for x in r["ink"]])) for k in N}; q = {k: W @ a / np.maximum(W @ b, 1) for k, (a, b) in H.items()}; no = (W @ (H[2][0] + H[3][0])) / np.maximum(W @ (H[2][1] + H[3][1]), 1); Q.append((q, no)); d = q[2] - q[1]; d2 = no - q[1]
            print(f"   {f * 100:2.0f} % of blank, {VN[w]:16s}: " + ", ".join(f"{N[k]} {q[k][-1]:.3f}" for k in N) + f"; axis less turn {d[-1]:+.3f} +- {d[:-1].std():.3f}; axis and slant less turn {d2[-1]:+.3f} +- {d2[:-1].std():.3f}")
        g = [Q[2][0][k] - Q[1][0][k] for k in N]; c = (Q[2][0][2] - Q[1][0][2]) - (Q[2][0][1] - Q[1][0][1]); print("        tipped less upright: " + ", ".join(f"{N[k]} {x[-1]:+.3f} +- {x[:-1].std():.3f}" for k, x in zip(N, g)) + f"; axis gains more than turn by {c[-1]:+.3f} +- {c[:-1].std():.3f}")
