"""o1.py BOX [NAME=]SUFFIX...: solves of a synthetic box against its exact turns, mean over the grids s0 s1 s3 (files BOX/<grid><suffix>.f32 at half resolution, `@` in SUFFIX stands for the grid).
near / all: pairs 1 mm apart of .5 - 2.5 true turns / of .5 and more, share right. lost / added: runs of 45 voxels outwards along rays from the scroll's centre holding over half a true turn, whose turns come out under
.75 / over 1.25 of the true ones (tools/wsmfull.py counts the same against the published field); kept: all turns over the true ones."""
import os; import sys, numpy as np
B = sys.argv[1]; R = os.path.expanduser("~/wsm/data/") + B + "/"; T = np.load(R + "truth.npz"); W = T["W"]; m = T["m"] & np.isfinite(W); n = W.shape; P = np.argwhere(m).astype(np.int32); rng = np.random.default_rng(5); U = np.loadtxt(os.path.expanduser(f"~/wsm/data/umb/{B}.txt"))
d = 1000 / 9.596 / 2; a = P[rng.integers(0, len(P), 1500000)]; v = rng.normal(size=a.shape); v *= d / np.linalg.norm(v, axis=1, keepdims=True); b = np.rint(a + v).astype(int); k = ((b >= 0) & (b < n)).all(1); a, b = a[k], b[k]; k = m[tuple(b.T)]; a, b = a[k], b[k]
dw = W[tuple(a.T)] - W[tuple(b.T)]; g = np.abs(dw); near, far = (g >= .5) & (g < 2.5), g >= .5
c = P[rng.integers(0, len(P), 600000)]; u = c[:, 1:] * 2 + .5 - U[0, 1:]; u /= np.linalg.norm(u, axis=1, keepdims=True); e = c.copy(); e[:, 1:] = np.rint(c[:, 1:] + 22.5 * u); k = ((e >= 0) & (e < n)).all(1); c, e = c[k], e[k]; k = m[tuple(e.T)]; c, e = c[k], e[k]; tw = W[tuple(e.T)] - W[tuple(c.T)]; k = np.abs(tw) > .5; c, e, tw = c[k], e[k], tw[k]; tw *= np.sign(np.median(tw))
print(f"{B}: near pairs {near.sum()}, all {far.sum()}, runs {len(tw)}"); print(f"{'':12s} near    all     lost   added  kept   | near by grid")
for it in sys.argv[2:]:
    nm, _, f = it.rpartition("="); M = []
    for s in ("s0", "s1", "s3"):
        F = np.fromfile(R + (f.replace("@", s) if "@" in f else s + f) + ".f32", np.float32).reshape(n); du = F[tuple(a.T)] - F[tuple(b.T)]
        if (np.abs(du - dw)[far] < .5).mean() < (np.abs(du + dw)[far] < .5).mean(): du = -du
        ok = np.abs(du - dw) < .5; x = F[tuple(e.T)] - F[tuple(c.T)]; h = np.isfinite(x); x = x * np.sign(np.nanmedian(x)); q = x[h] / tw[h]; M.append((ok[near].mean(), ok[far].mean(), (q < .75).mean(), (q > 1.25).mean(), x[h].sum() / tw[h].sum()))
    r = np.mean(M, 0); print(f"{nm or f:12s} {r[0]:.4f}  {r[1]:.4f}  {r[2]:.3f}  {r[3]:.3f}  {r[4]:.3f}  | " + " ".join("%.3f" % x[0] for x in M))
