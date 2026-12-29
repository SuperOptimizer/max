"""bridge.py [laysolve.so]: the filling of tools/bench/p3/bridge.py (poisson) by laysolve.c's levels, and the slow way without it, against the equations solved outright, on a made-up sheet with holes, some at its rims, one of a single point, and bits of a hole that touch no known ground (PHerc1447, 27 Dec: these made the answer of a whole window not finite).
Wanted: by levels within .02 cells everywhere and nearer than the slow way; the same bytes when done again"""
import os, sys, tempfile, numpy as np
D = tempfile.TemporaryDirectory(); so = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "bin/laysolve.so"); assert os.path.exists(so), "build it first: " + so
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/bench/p3")); os.chdir(D.name); os.environ["LAYSOLVE"] = so; h, w = 220, 900; open("s.txt", "w").write(f"{2 * h} {2 * w} 0 0 4"); sys.argv = ["bridge.py", "s", "l.npz"]; import bridge as B
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
r = np.random.default_rng(4); y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij"); X = np.stack([y * 8., 900 + 600 * np.sin(x * .012), 900 + 600 * np.cos(x * .012)], 2).astype("f4") + r.normal(size=(h, w, 3)).astype("f4") * .3
K = gaussian_filter(r.random((h, w)), 4) > .497; K[60:200, 300:640] = False; K[:, :40] = False; K[20:40, 100:130] = True; K[30, 110] = False; un = ~K; un[-9:] = False; un[0, 500:] = False   # some of the holes' rims are open
for i, j, k in ((100, 400, 1), (100, 500, 25)): K[i - 5:i + k + 5, j - 5:j + k + 5] = un[i - 5:i + k + 5, j - 5:j + k + 5] = False; un[i:i + k, j:j + k] = True   # two bits on their own
code = np.where(un | K, np.repeat(np.repeat(r.integers(0, 6, (h // 20, w // 20)), 20, 0), 20, 1), 0).astype("i1"); code[95:130, 495:530] = 1; X0 = X + r.normal(size=(1, 1, 3)).astype("f4") * 5; X0[code == 2] += 9; st = np.where(K[..., None], X, X[K].mean(0)).astype("f4"); fast = B.FAST; assert fast
a, b = B.poisson(st, K, un, X0, code), B.poisson(st, K, un, X0, code); assert np.isfinite(a).all(), "an answer that is not finite"; assert (a == b).all(), "not the same bytes again"; B.FAST = None; slow = B.poisson(st, K, un, X0, code)
n = int(un.sum())   # the equations, as poisson() hands them on, solved outright
class Lay:
    def __init__(s, x, a, b, w, d, nt): s.A = csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)); s.A = csr_matrix((d, (np.arange(n),) * 2), (n, n)) - s.A
    def __call__(s, B_, x, tol, its): return (np.stack([spsolve(s.A.tocsc(), B_[:, i]) for i in (0, 1)], 1),)
B.FAST, B.Solver = fast, Lay; true = B.poisson(st, K, un, X0, code); own = np.zeros((h, w), bool); own[95:130] = True; own[:, :395] = own[:, 530:] = False; own = own[un]; e, f = (np.linalg.norm(v - true, axis=1) for v in (a, slow)); o = e[own].max(); e, f = e[~own], f[~own]; print(f"{n} points: by levels off by {np.median(e):.1e} (median), {e.max():.1e} (most) cells; the slow way {np.median(f):.1e}, {f.max():.1e}"); assert np.isfinite(true).all() and e.max() < .02 and e.max() < f.max()
z = np.zeros((h, w), bool); z[100:125, 500:525] = True; q = (a - st[un])[z[un]]; z[:] = False; z[100, 400] = True; p = abs((a - st[un])[z[un]]).max(); t = np.linalg.norm(q.mean(0)); print(f"the bits on their own: the single point moved by {p:.3f} cells, the middle of the other by {t:.3f}, its points against each other by {q.std(0).max():.0f}; off from the answer outright by {o:.2f} at most"); assert p < .01 and t < 1 and o < 1
print("PASS")
