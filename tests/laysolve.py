"""laysolve.py [laysolve.so]: laysolve.c, the solver by threads of the flat layout (tools/bench/p3/laysheet.py), against the same in numpy and scipy, on a rolled sheet of 4 turns with holes, loose bits, a point on its own and links told twice.
Wanted: directions and places as the slow way gives them; what is left of the equations truly as small as said; the same bytes from 1, 3 and 8 threads; parts numbered as scipy's connected_components"""
import os, sys, tempfile, numpy as np
D = tempfile.TemporaryDirectory(); so = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "bin/laysolve.so"); assert os.path.exists(so), "build it first: " + so
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/bench/p3")); os.chdir(D.name); open("slabs.txt", "w").write("0 0 0 1024 0 1024\n"); os.environ.update(LAYSOLVE=so, NT="8", STEPS="2000", STEPS2="2000", TOL="1e-3"); sys.argv = sys.argv[:1]
import laysheet as L
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
r = np.random.default_rng(3); H, W = 150, 1200; i = np.arange(H * W).reshape(H, W); g = r.random((H, W)) > .1; g[40:70, 300:380] = g[:, 900] = False; g[100, 901:] = False   # a sheet of 150 x 1200 bits of 6 cells: holes, and two cuts that leave a bit loose
t = np.zeros(W)
for k in range(1, W): t[k] = t[k - 1] + 6 / np.hypot(200 + 20 * t[k - 1], 20)   # the angle: 6 cells of length each
R = 200 + 20 * t; z = np.repeat(np.arange(H) * 6., W); x = np.stack([z, np.tile(R * np.sin(t), H), np.tile(R * np.cos(t), H)], 1) + r.normal(size=(H * W, 3)) * .3; n = np.stack([np.zeros(H * W), np.tile(np.sin(t), H), np.tile(np.cos(t), H)], 1) + r.normal(size=(H * W, 3)) * .05; n = L.unit(n)
a, b = np.r_[i[:, :-1].ravel(), i[:-1].ravel(), i[:-1, :-1].ravel()], np.r_[i[:, 1:].ravel(), i[1:].ravel(), i[1:, 1:].ravel()]; ok = g.ravel()[a] & g.ravel()[b] & (r.random(len(a)) > .1); a, b = a[ok], b[ok]; a, b = np.r_[a, a[:500]], np.r_[b, b[:500]]; s = r.random(len(a)) > .5; a, b = np.where(s, a, b), np.where(s, b, a); w = r.integers(1, 33, len(a)).astype("f8")
l = connected_components(csr_matrix((np.ones(len(a), "i1"), (a, b)), (H * W, H * W)), False)[1]; assert (l == L.parts(H * W, a, b)).all(), "parts"; big = l == np.bincount(l).argmax(); print(f"{H * W} points, {len(a)} links, {l.max() + 1} parts, the largest {big.sum()}")
T = np.tile(t, H) / (2 * np.pi); F = np.zeros((H * W, 3)); q = r.random(H * W) > .5; F[q] = np.cross([1., 0, 0], n[q]); FAST = L.FAST; o = {}
for nm, lib, nt in (("slow", None, 8), ("8", FAST, 8), ("3", FAST, 3), ("1", FAST, 1)):
    L.FAST, L.NT = lib, nt; o[nm] = [(E := L.upright(x, n, a, b, w, .0003, f)), *L.lay(x, n, E, a, b, w, T, z, h)[:2]] if (f := F) is not None and (h := 1.) else None
L.FAST = FAST; far = lambda p, q: float(np.linalg.norm((p - q)[big].reshape(big.sum(), -1), axis=1).max()); mid = lambda p, q: (p - q) - np.median((p - q)[big], 0)
for k in ("3", "1"): assert all((u == v).all() for u, v in zip(o["8"], o[k])), k + " threads: not the bytes of 8"
d = [far(o["slow"][0], o["8"][0]), far(mid(o["slow"][1], o["8"][1]), 0 * o["8"][1]), far(o["slow"][2], o["8"][2])]; print("largest part, slow way against fast: directions first off by %.1e at most, places %.1e cells, directions at the end %.1e" % tuple(d)); assert d[0] < 1e-3 and d[1] < .05 and d[2] < 1e-3
for cx in (0, 1):   # what is left, worked out anew
    n_ = H * W; e = np.array([2e-8, 3e-6]); d0 = np.bincount(a, w, n_) + np.bincount(b, w, n_)
    if cx: ph = np.exp(1j * r.normal(size=len(a))).astype("c8").astype("c16"); d0 = d0 + .01; W_ = coo_matrix((np.r_[w * ph, w * ph.conj()], (np.r_[a, b], np.r_[b, a])), (n_, n_)).tocsr(); B = r.normal(size=(n_, 2)); S = L.Solver(x, a, b, w * ph, d=d0, nt=8); X, it, res = S(B, 0 * B, 1e-6, 500); v = X.copy().view("c16")[:, 0]; left = [np.linalg.norm(B.copy().view("c16")[:, 0] - (d0 * v - W_ @ v)) / np.linalg.norm(B)]
    else: W_ = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n_, n_)).tocsr(); y = r.normal(size=(n_, 2)); B = d0[:, None] * y - W_ @ y + e * y; S = L.Solver(x, a, b, w, e=e, nt=8); X, it, res = S(B, 0 * B, 1e-6, 500); left = [np.linalg.norm(B[:, c] - (d0 * X[:, c] - W_ @ X[:, c] + e[c] * X[:, c])) / np.linalg.norm(B[:, c]) for c in (0, 1)]
    print(f"{'turned links' if cx else 'places'}: levels {S.lv}, {it} steps, said {np.max(res):.1e}, truly {np.max(left):.1e}"); assert np.max(left) < 1.2e-6 and it < 120
print("PASS")
