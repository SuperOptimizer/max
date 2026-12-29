"""atlasjudge.py ATLAS.npz PREFIX NZ,NY,NX OZ,OY,OX UMB SENSE [STEP_MM 3.6]: a slab's field (uw vote: PREFIX.num.i16, .phi.i8) read at ATLAS-30K's points: one patch lies on one sheet, so its number + phase is one value, up to the count's seam (closed here as slabcut.py closes it).
Said: points with a number; steps of STEP_MM along rows and columns with a number at both ends that differ by a turn (over .5); the same against the patch's own commonest value; errors by patch, drawn 1000 times. What a blind reading would give: the same steps with one end moved 1, 2 sheets' distance along nothing: the patch's points shuffled among patches"""
import sys, numpy as np
A = sys.argv; Z = np.load(A[1]); S = tuple(int(v) // 2 for v in A[3].split(",")); O = np.array([int(v) for v in A[4].split(",")]); U = np.loadtxt(A[5]); sn = int(A[6]); st = float(A[7]) if len(A) > 7 else 3.6; num = np.memmap(A[2] + ".num.i16", "i2", "r", shape=S); phi = np.memmap(A[2] + ".phi.i8", "i1", "r", shape=S); um = 9.362e-3; R = []; W = []
def at(P):   # the value in the point's cell, else the nearest within 2 cells along z, y, x
    q = np.floor((np.nan_to_num(P, nan=-9e3) - O) / 2).astype("i8"); v = np.full(len(P), np.nan)
    for d in [(0, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]:
        i = q + d; g = ((i >= 0) & (i < S)).all(1) & np.isnan(v); k = np.nonzero(g)[0]; n = num[tuple(i[k].T)].astype("f4"); m = n > -32768; v[k[m]] = n[m] + phi[tuple(i[k[m]].T)] / 254.
    cy, cx = (np.interp(P[:, 0], U[:, 0], U[:, j]) for j in (1, 2)); return np.where((P[:, 1] < cy) & (P[:, 2] < cx), v - sn, v)
for k in Z.files:
    P = Z[k]; h, w = P.shape[:2]; ok = np.isfinite(P[..., 0]); T = np.full((h, w), np.nan); T[ok] = at(P[ok].astype("f8")); inn = ok & (P[..., 0] >= O[0]) & (P[..., 0] < O[0] + 2 * S[0])
    if inn.sum() < 50: continue
    f = np.isfinite(T); r = [inn.sum(), (f & inn).sum(), 0, 0, 0, 0]
    if f.any(): t = T[f]; c = np.rint(t[:, None] - t[None, ::max(1, len(t) // 200)]); a = (abs(t[:, None] - t[None, ::max(1, len(t) // 200)]) < .5).sum(0); b = t[::max(1, len(t) // 200)][a.argmax()]; r[4], r[5] = (abs(t - b) > .5).sum(), f.sum()
    sp = np.nanmedian(np.linalg.norm(np.diff(P, axis=1), axis=-1)) if w > 1 else 2.; n = max(1, int(round(st / um / sp)))
    for ax in (0, 1):
        if T.shape[ax] <= n: continue
        a, b = (T[n:], T[:-n]) if ax == 0 else (T[:, n:], T[:, :-n]); g = np.isfinite(a) & np.isfinite(b); r[2] += (abs(a[g] - b[g]) > .5).sum(); r[3] += g.sum()
    R.append(r); W.append(k)
R = np.array(R, "f8"); rng = np.random.default_rng(826); f = lambda q: (q[:, 1].sum() / q[:, 0].sum(), q[:, 2].sum() / max(q[:, 3].sum(), 1), q[:, 4].sum() / max(q[:, 5].sum(), 1)); v = f(R); e = np.std([f(R[rng.integers(0, len(R), len(R))]) for _ in range(1000)], 0); p = R[:, 2] / np.maximum(R[:, 3], 1)
print(f"{len(R)} patches, {int(R[:, 0].sum())} points in the slab, grid step {sp * um * 1000:.0f} um: with a number {v[0]:.3f} +- {e[0]:.3f}; steps of {st} mm to another number {v[1]:.4f} +- {e[1]:.4f} of {int(R[:, 3].sum())}; points off their patch's commonest number {v[2]:.3f} +- {e[2]:.3f}; patches without a wrong step {(p[R[:, 3] > 0] == 0).mean():.3f}, over .2: {(p > .2).mean():.3f}")
print("worst:", [(W[i], round(p[i], 2), int(R[i, 3])) for i in np.argsort(-p)[:6]])
