"""depthjudge.py LIST KINDS.npz NAME=DUMP ..: the hand labels of twinjudge.py's windows read at a depth: every labelled cell's answer is taken d cells of 9.6 um along the sheet's normal from it, d = -5 to 5, plus: into the sheet (the side where the scan is papyrus for longer), and the area under the curve given for each d, a scroll at a time; then with every net at its own best d, and with the greatest answer within 2 cells round the cell.
The normal: the least axis of the labelled cells within 4 cells (a labelled shell is flat); cells whose surrounding is no sheet (least axis over .6 of the middle one) are left out, for all nets alike. Errors: groups of windows drawn afresh, 1,000 times, the same draw for all"""
import sys, os, numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from scipy.ndimage import map_coordinates, maximum_filter, gaussian_filter
from scipy.spatial import cKDTree
import twinjudge as TJ
D = np.arange(-5, 6); NB = 512
def raw(dump, lst):
    f = open(dump, "rb")
    for l in open(lst):
        h = np.frombuffer(f.read(48), "<f8"); K = int(h[4]) - 2 * int(h[5]); a = np.frombuffer(f.read(4 * K ** 3), "<f4").reshape(K, K, K); k = np.frombuffer(f.read(K ** 3), "u1").reshape(K, K, K); yield a, k, np.frombuffer(f.read(K ** 3), "u1").reshape(K, K, K)
def main():
    lst, kin = sys.argv[1:3]; nets = [a.split("=", 1) for a in sys.argv[3:]]; g = np.load(kin)["g"]; n = len(g); rg = np.random.default_rng(0); H = {m: np.zeros((n, len(D) + 1, 2, NB)) for m, _ in nets}; kept = np.zeros((n, 2)); prof = []
    for i, W in enumerate(zip(*(raw(f, lst) for _, f in nets))):
        k, s = W[0][1], W[0][2]; q = np.argwhere(k > 0); ink = k[tuple(q.T)] > 127
        if len(q) < 60: continue
        u = rg.permutation(len(q))[:6000]; t = cKDTree(q); P = q[u].astype(float); nb = t.query_ball_point(P, 4); N = np.zeros((len(u), 3)); ok = np.zeros(len(u), bool)
        for j, b in enumerate(nb):
            if len(b) < 12: continue
            x = q[b] - q[b].mean(0); w, E = np.linalg.eigh(x.T @ x / len(b)); N[j] = E[:, 0]; ok[j] = w[0] < .36 * w[1]
        pa = ((s & 2) > 0).astype("f4"); R = lambda d: map_coordinates(pa, (P + d * N).T, order=1, mode="nearest"); side = sum(R(d) for d in range(1, 6)) - sum(R(-d) for d in range(1, 6)); ok &= side != 0; N *= np.sign(side)[:, None]; P, N, y = P[ok], N[ok], ink[u][ok]; kept[i] = len(u), ok.sum()
        prof.append((y, np.stack([map_coordinates(pa, (P + d * N).T, order=1, mode="nearest") for d in D], 1)))
        for (m, _), (A, _, _) in zip(nets, W):
            v = [map_coordinates(A, (P + d * N).T, order=1, mode="nearest") for d in D] + [maximum_filter(A, 5)[tuple(P.astype(int).T)]]
            for j, x in enumerate(v): b = (np.log(np.maximum(x, 0) / 1e-4 + 1) / np.log(1e4 + 1) * NB).clip(0, NB - 1).astype(int); H[m][i, j] = np.bincount(y * NB + b, minlength=2 * NB).reshape(2, NB)
    print("cells asked %d, on a sheet %d" % tuple(kept.sum(0))); y = np.concatenate([p[0] for p in prof]); p = np.concatenate([p[1] for p in prof]); print("papyrus by depth, blank cells:", " ".join(f"{d:+d}:{v:.2f}" for d, v in zip(D, p[~y].mean(0))), "| ink cells:", " ".join(f"{d:+d}:{v:.2f}" for d, v in zip(D, p[y].mean(0))))
    for sc in (0, 1):
        ix = np.flatnonzero(g[:, 0] == sc); _, c = np.unique(g[ix], axis=0, return_inverse=True); c = c.ravel(); G = c.max() + 1; w = np.concatenate([np.ones((1, len(ix)))] + [np.bincount(rg.integers(0, G, G), minlength=G)[None, c] for _ in range(1000)]); S = {}
        for m, _ in nets:
            X = np.einsum("wi,idkb->wdkb", w, H[m][ix]); b, k = X[:, :, 0], X[:, :, 1]; cb = np.cumsum(b, 2); S[m] = (k * (cb - b / 2)).sum(2) / np.maximum(k.sum(2) * cb[:, :, -1], 1)
            z = S[m][0]; mb = X[0, :, 0] @ np.arange(NB) / np.maximum(X[0, :, 0].sum(1), 1); print(("PHerc0306B", "PHerc0343")[sc], m, "by depth:", " ".join(f"{d:+d}:{v:.3f}" for d, v in zip(D, z)), f"| best {D[z[:-1].argmax()]:+d}: {z[:-1].max():.4f} | greatest within 2 cells: {z[-1]:.4f}")
        a = nets[0][0]
        for m, _ in nets[1:]:
            ja, jm, j0 = S[a][0, :-1].argmax(), S[m][0, :-1].argmax(), list(D).index(0); f = lambda j, o: "%+.4f +- %.4f" % ((S[m][:, j] - S[a][:, o])[0], (S[m][1:, j] - S[a][1:, o]).std()); print(f"   {m} less {a}: at the label {f(j0, j0)}; each at its best {f(jm, ja)}; greatest within 2 cells {f(-1, -1)}")
if __name__ == "__main__": main()
