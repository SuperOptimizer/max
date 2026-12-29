"""patch.py: a piece of sheet from the CT's normals alone, solved as a whole: height h(u, v) over the plane of the seed's normal, its slopes those of the CT's structure tensor at the surface itself, least squares over all of it (DCT), a few rounds.
So an error at one place is outvoted by the ways round it, which a single walk (walk.py) cannot. patch.py BOX fibres: against the traced fibres"""
import sys, os, numpy as np
from scipy.fft import dctn, idctn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from walk import Box, ev
G, HW = int(ev("G", 8)), int(ev("HW", 16)); M = 2 * HW + 1; gu = np.arange(-HW, HW + 1.) * G; ck = 2 - 2 * np.cos(np.pi * np.arange(M) / M); LAP = ck[:, None] + ck[None]; LAP[0, 0] = 1
def poisson(p, q):   # slopes on the edges (n, M, M - 1 along v), (n, M - 1, M): the height, least squares
    d = np.zeros((p.shape[0], M, M)); d[:, :, :-1] += p; d[:, :, 1:] -= p; d[:, :-1] += q; d[:, 1:] -= q; H = dctn(-d, axes=(1, 2), type=2); H /= LAP; H[:, 0, 0] = 0; return idctn(H, axes=(1, 2), type=2)
def patches(X, P, rounds=int(ev("ROUNDS", 8)), T=None):
    """P (3, n): h (n, M, M), places (3, n, M, M), papyrus with a plain direction (n, M, M). u the direction T if given"""
    n = P.shape[1]; W = X.normal(P); T = np.where(abs(W[:1]) < .7, np.array([[1.], [0], [0]]), np.array([[0], [1.], [0]])) if T is None else T; U = T - (T * W).sum(0) * W; U /= np.linalg.norm(U, axis=0); V = np.cross(W.T, U.T).T; e = lambda a: a[:, :, None, None]; B = e(P) + e(U) * gu[:, None] + e(V) * gu; h = np.zeros((n, M, M)); ref = np.broadcast_to(e(W), (3, n, M, M)).reshape(3, -1)
    for r in range(rounds):
        Q = (B + e(W) * h).reshape(3, -1); N = X.normal(Q, ref).reshape(3, n, M, M); c = X.cell(Q); ok = (X.pap[c] & (X.pl[c] > .25)).reshape(n, M, M) & ((Q > 4) & (Q < X.n[:, None] - 4)).all(0).reshape(n, M, M); d = np.maximum((N * e(W)).sum(0), .3); su, sv = (np.where(ok, (-(N * e(k)).sum(0) / d).clip(-2, 2) * G, np.nan) for k in (U, V))
        cur = (np.diff(h, axis=2), np.diff(h, axis=1)); E = lambda s, ax, c_: np.where(np.isfinite(m := (s[(slice(None),) * ax + (slice(1, None),)] + s[(slice(None),) * ax + (slice(0, -1),)]) / 2), m, c_)   # where the CT says nothing: as it lies now
        p, q = E(sv, 2, cur[0]), E(su, 1, cur[1]); h2 = poisson(p, q); res = np.sqrt((np.mean((np.diff(h2, axis=2) - p) ** 2, (1, 2)) + np.mean((np.diff(h2, axis=1) - q) ** 2, (1, 2))) / 2); h = h2 - h2[:, HW, HW][:, None, None]
    patches.res = res; return h, B + e(W) * h, ok, (U, V, W)
if __name__ == "__main__":
    D = sys.argv[1]; X = Box(D); fz = np.load("data/fib/all.npz"); q = fz["pts"] - X.o; cid = np.repeat(np.arange(len(fz["off"]) - 1), np.diff(fz["off"])); inn = ((q > 24) & (q < X.n - 24)).all(1); run = np.r_[0, np.cumsum(~inn)]; rng = np.random.default_rng(5); fam = fz["fam"][cid]
    for f in "HV":
        for L in (17, 20):
            k = np.arange(len(q) - L); k = k[(cid[k] == cid[k + L]) & (run[k + L + 1] == run[k]) & (fam[k] == f)]
            if len(k) < 100: continue
            k = rng.choice(k, min(int(ev("NF", 1500)), len(k)), replace=False); P, R = q[k].T, q[k + L].T; h, Y, ok, (U, V, W) = patches(X, P); d = R - P; a, b, c = ((d * v).sum(0) for v in (U, V, W)); i, j = a / G + HW, b / G + HW; g = (i > 0) & (j > 0) & (i < M - 1) & (j < M - 1); i0, j0 = np.floor(i).astype(int).clip(0, M - 2), np.floor(j).astype(int).clip(0, M - 2); fi, fj = i - i0, j - j0; m = np.arange(len(k)); z = h[m, i0, j0] * (1 - fi) * (1 - fj) + h[m, i0 + 1, j0] * fi * (1 - fj) + h[m, i0, j0 + 1] * (1 - fi) * fj + h[m, i0 + 1, j0 + 1] * fi * fj; e = (c - z)[g] * np.abs((X.normal(R) * W).sum(0))[g]; cl = ok.mean((1, 2))[g]; o = np.argsort(-cl); bad = abs(e) > 6; print(f"{f} {6 * L}: {g.sum()} over 6 voxels off {bad.mean():.3f}, clearest half {bad[o[:len(o) // 2]].mean():.3f}; |e| p50 75 90 {np.percentile(abs(e), [50, 75, 90]).round(1)}, mean {e.mean():.2f}", flush=True)
