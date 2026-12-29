"""walk.py: papyrus followed by the CT alone (docs/wsm.md, "The straightened scroll as a judge"). A module, and
walk.py BOX fibres: the walker against the traced fibres of PHerc0332: BOX/walk-fib.npz
walk.py BOX draw N OUT.npz [LEN 480]: N walks from evenly drawn papyrus, half level half upright, a second walk one spacing further out beside each"""
import sys, os, numpy as np
from scipy.ndimage import map_coordinates
ev = lambda k, d: float(os.environ.get(k, d)); HP = int(ev('HP', 15)); ST = 4; PA = ev('PA', 3); NP = int(ev('NP', 1)); COR = ev('COR', 1); MINC = ev('MINC', .3); FS = int(ev('FS', 1))   # half the patch, points each way, correction on, the least correlation that corrects
h_ = np.arange(-HP, HP + 1.); LG = np.arange(-2, 2.01, .5)
class Box:
    def __init__(s, D):
        s.D = D; B = np.array(open(D + "/box.txt").read().split(), float); s.o = B[[0, 2, 4]]; s.n = (B[[1, 3, 5]] - s.o).astype(int); s.ct = np.fromfile(D + "/ct.u8", np.uint8).reshape(s.n); N = np.load(D + "/norm.npy"); a, b = ((N[:, c].astype("f4") - 1) / 127 - 1 for c in (0, 1)); nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); s.nv = nv / np.linalg.norm(nv, axis=0); s.pap = N[:, 0] > 0; s.pl = N[:, 2] / 255.
    def cell(s, P): return tuple(np.clip((P[k] // v).astype(int), 0, m - 1) for k, (v, m) in enumerate(zip((8, 4, 4), s.pap.shape)))
    def normal(s, P, was=None):   # the mean of the 8 cells about, signs made alike
        g = [P[k] / v - .5 for k, v in enumerate((8, 4, 4))]; i = [np.floor(q).astype(int) for q in g]; f = [q - j for q, j in zip(g, i)]; ref = s.nv[(slice(None),) + s.cell(P)] if was is None else was; N = 0
        for e in np.ndindex(2, 2, 2): j = tuple(np.clip(i[k] + e[k], 0, s.pap.shape[k] - 1) for k in range(3)); v = s.nv[(slice(None),) + j]; w = np.prod([f[k] if e[k] else 1 - f[k] for k in range(3)], 0) * s.pap[j] * s.pl[j] + 1e-6; N = N + v * np.sign((v * ref).sum(0) + 1e-9) * w
        return N / np.linalg.norm(N, axis=0)
    def prof(s, P, V, T):   # the CT along V about P, mean over a patch of 9 x 9: (walks, heights)
        U2 = np.cross(V.T, T.T).T; out = 0
        for a in np.arange(-NP, NP + 1) * PA / NP:
            for b in np.arange(-NP, NP + 1) * PA / NP: X = P[:, :, None] + (a * T + b * U2)[:, :, None] + V[:, :, None] * h_; out = out + map_coordinates(s.ct, X.reshape(3, -1) - .5, order=1, output="f4").reshape(P.shape[1], -1)
        return out / (2 * NP + 1) ** 2
def ncc(A, B, lag):   # A shifted by lag against B, on their common part
    k = int(round(abs(lag) * 2)); n = A.shape[1]; g = np.arange(n) + lag; i = np.floor(g).astype(int); f = g - i; ok = (i >= 0) & (i + 1 < n); i, f = i[ok], f[ok].astype("f4"); a = A[:, i] * (1 - f) + A[:, i + 1] * f; b = B[:, ok]; a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-3)
def follow(X, P, steps, turn=None, keep=ev('KEEP', .8), T0=None):
    """from P (3, n) either by steps[k] (3, n) displacements given for each step (their part along the normal is dropped), or straight on along T0. -> places (steps + 1, 3, n), correlation, its fall at 1.5 voxels, papyrus (steps, n)"""
    P = P.astype("f8").copy(); n = P.shape[1]; V = X.normal(P); m = steps if T0 is not None else len(steps); T = T0.copy() if T0 is not None else steps[0].copy(); T -= (T * V).sum(0) * V; T /= np.linalg.norm(T, axis=0) + 1e-9; R = X.prof(P, V, T); W = [P.copy()]; C, S, G = [], [], []
    for k in range(m):
        d = T * ST if T0 is not None else steps[k]; d = d - (d * V).sum(0) * V; Q = P + d; V2 = X.normal(Q, V); q = X.cell(Q); g = X.pap[q] & (X.pl[q] > .25); V2 = np.where(g, V2, V); d2 = T * ST if T0 is not None else steps[k]; vm = V + V2; vm /= np.linalg.norm(vm, axis=0); Q = P + d2 - (d2 * vm).sum(0) * vm; T = (T if T0 is not None else steps[k].copy()); T = T - (T * V2).sum(0) * V2; T /= np.linalg.norm(T, axis=0) + 1e-9
        A = X.prof(Q, V2, T); c = np.stack([ncc(A, R, l) for l in LG]); b = c.argmax(0); i = np.arange(n); lo, hi = c[np.maximum(b - 1, 0), i], c[np.minimum(b + 1, len(LG) - 1), i]; den = 2 * c[b, i] - lo - hi; fr = np.where((b > 0) & (b < len(LG) - 1) & (den > 1e-6), .5 * (hi - lo) / np.maximum(den, 1e-6), 0); l = LG[b] + .5 * fr; best = c[b, i]; far = np.maximum(ncc(A, R, -3.), ncc(A, R, 3.)); l = np.where(best > MINC, l, 0) * COR; P = Q + V2 * l; V = V2
        g2 = h_[None] + l[:, None]; j = np.clip(np.floor(g2 + HP).astype(int), 0, len(h_) - 2); f = np.clip(g2 + HP - j, 0, 1); A = np.take_along_axis(A, j, 1) * (1 - f) + np.take_along_axis(A, j + 1, 1) * f; R = keep * R + (1 - keep) * A; W.append(P.copy()); C.append(best); S.append(best - far); G.append(g & ((P > 20) & (P < X.n[:, None] - 20)).all(0))
    return np.stack(W), np.stack(C), np.stack(S), np.stack(G)
def fibres(D, n=20000, L=80, only=None):
    X = Box(D); fz = np.load("data/fib/all.npz"); q = fz["pts"] - X.o; cid = np.repeat(np.arange(len(fz["off"]) - 1), np.diff(fz["off"])); inn = ((q > 24) & (q < X.n - 24)).all(1); run = np.r_[0, np.cumsum(~inn)]; k = np.arange(len(q) - L); k = k[(cid[k] == cid[k + L]) & (run[k + L + 1] == run[k])]; rng = np.random.default_rng(5); k = np.sort(rng.choice(k, min(n, len(k)), replace=False)); F = q[k[:, None] + np.arange(0, L + 1, 2)].transpose(1, 2, 0); sub = np.repeat(np.diff(F, axis=0) / FS, FS, 0); w, c, s, g = follow(X, F[0], sub); w = w[::FS]; c, s = (v.reshape(-1, FS, v.shape[1]).mean(1) for v in (c, s)); g = g.reshape(-1, FS, g.shape[1]).all(1); V = np.stack([X.normal(F[i]) for i in range(len(F))]); e = ((w - F) * V).sum(1); return X, k, fz["fam"][cid[k]], e, c, s, g, F
if __name__ == "__main__":
    D, what = sys.argv[1:3]
    if what == "fibres":
        X, k, fam, e, c, s, g, F = fibres(D, int(ev("NF", 20000))); np.savez(D + "/walk-fib.npz", k=k, fam=fam, e=e.astype("f4"), c=c.astype("f4"), s=s.astype("f4"), g=g, F=F.astype("f4"))
        for i, L_ in ((8, 100), (17, 200), (40, 480)): q = np.argsort(-c[:i].mean(0)); bad = abs(e[i]) > 6; print(f"{L_}: over 6 voxels off {bad.mean():.3f}, clearest half {bad[q[:len(q) // 2]].mean():.3f}, quarter {bad[q[:len(q) // 4]].mean():.3f}; H {bad[fam == 'H'].mean():.3f} V {bad[fam == 'V'].mean():.3f}", end=" | ")
        print(e.shape[1], "walks, correlation p10 50", np.percentile(c, [10, 50]).round(2))
    elif what == "draw":
        N, out = int(sys.argv[3]), sys.argv[4]; X = Box(D); L = int(sys.argv[5]) if len(sys.argv) > 5 else 480; rng = np.random.default_rng(17); z, y, x = np.nonzero(X.pap & (X.pl > .5)); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.]); C = C[:, ((C > 26) & (C < X.n[:, None] - 26)).all(0)]; C = C[:, rng.choice(C.shape[1], N)]; V = X.normal(C); up = np.arange(N) % 2 == 1; T = np.where(up, np.array([[1.], [0], [0]]), np.cross(V.T, [1., 0, 0]).T) * rng.choice([-1, 1], N); w, c, s, g = follow(X, C, L // ST, T0=T); np.savez(out, w=w.astype("f4"), c=c.astype("f4"), s=s.astype("f4"), g=g, up=up); print(w.shape, "correlation p10 50", np.percentile(c, [10, 50]).round(2))
