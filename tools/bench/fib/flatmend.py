"""flatmend.py DIR C0 C1 [--template FILE] [--draw]: pull a laid strip back into its sheet (docs/fibre.md, 13, mending): sheets wave over the fibres behind them, in .2 mm, and a strip laid through patches of a 32-voxel block cuts through the waves
At every half cell (.0375 mm) the scan's grey along the normal, -4 .. 4 voxels; its profile is laid against the profile of well-lying ground at every shift; the best shift, small ones preferred (LAM), smoothed over some .1 mm, moves the strip's place. Grey alone; no fibre, no ink and no count has a say. At most 4 voxels.
Reads and writes DIR as flatdraw.py does; DIR/mend.npy [h, w] voxels along the normal. --template: 9 greys; without it the profile is made from the piece's own trusted ground and written to DIR/mend-template.npy. --draw: pictures p1 (pulled), p2 (the pull with its sign turned round), p3 (the pull laid 3 mm further down)"""
import sys, os, numpy as np; from flatdraw import *; from scipy.ndimage import gaussian_filter as gf
K9 = np.arange(-4, 5); SH = np.arange(-4, 4.1, .5); LAM = 30.
def profile(V, P, N, h, w):   # P, N on half cells, four places a half cell -> [9, h, w]
    return np.stack([V.at(P + N * d).reshape(h * 2, w * 2) for d in K9]).reshape(9, h, 2, w, 2).mean((2, 4)).astype("f4")
def fit(U, t):
    C = np.stack([((U - np.interp(K9 - s, np.r_[-9, K9, 9], np.r_[50, t, 66])[:, None, None]) ** 2).mean(0) + LAM * s * s for s in SH]); i = C.argmin(0); j = np.clip(i, 1, len(SH) - 2); a, b, e = (np.take_along_axis(C, (j + o)[None], 0)[0] for o in (-1, 0, 1)); return SH[i], SH[j] + .25 * np.clip((a - e) / np.maximum(a - 2 * b + e, 1e-3), -1, 1)
def learn(U, tr):   # the profile of trusted ground, made sharper by laying it against itself three times
    t = np.median(U[:, tr], 1)
    for _ in range(3):
        d = fit(U, t)[0]; T = []
        for q, x in zip(K9, t): a = np.rint(d + q + 4).astype(int); o = (a >= 0) & (a < 9) & tr; T.append(np.median(np.take_along_axis(U, np.clip(a, 0, 8)[None], 0)[0][o]) if o.sum() > 1000 else x)
        t = np.array(T)
    return t
if __name__ == "__main__":
    A = sys.argv; D, c0, c1 = A[1], int(A[2]), int(A[3]); t = np.load(A[A.index("--template") + 1]) if "--template" in A else None; DR = "--draw" in A; Z = np.load(D + "/ground.npz"); X, G = Z["X"], Z["g"]; h, w = X.shape[:2]; N = normals(X); f = D + "/mend.npy"; M = np.load(f) if os.path.exists(f) else np.full((h, w), np.nan, "f4"); F = {e: np.memmap(f"{D}/pic{e}.u8", "u1", "r+" if os.path.exists(f"{D}/pic{e}.u8") else "w+", shape=(h * S, w * S)) for e in ("p1", "p2", "p3")} if DR else {}
    def quarter(A, a, b):   # a grid's values at four places a cell and side, columns a .. b (half cell i: round place i / 2)
        y, x = np.arange(h * 4) / 4 - .125, np.arange((b - a) * 4) / 4 - .125 + a; y, x = np.clip(y, 0, h - 1.001), np.clip(x, 0, w - 1.001); i, j = y.astype(int), x.astype(int); u, v = (y - i)[:, None, None], (x - j)[None, :, None]; return (A[i][:, j] * (1 - u) + A[i + 1][:, j] * u) * (1 - v) + (A[i][:, j + 1] * (1 - u) + A[i + 1][:, j + 1] * u) * v
    for c in range(c0, c1, 256):
        n = min(256, c1 - c); a, b = max(c - 12, 0), min(c + n + 12, w); P, Q = quarter(X, a, b).reshape(-1, 3), quarter(N, a, b).reshape(-1, 3); k = np.isfinite(P[:, 0]) & np.isfinite(Q[:, 0]); P0, Q0 = np.where(k[:, None], P, P[k][0]), np.where(k[:, None], Q, 0); V = Pieces(os.environ.get("FLAT_CT", D + "/ct"), np.concatenate([P[k][::3] + Q[k][::3] * d for d in (-6, 0, 6)])); U = profile(V, P0, Q0, h * 2, (b - a) * 2); ok = k.reshape(h * 2, 2, -1, 2).all((1, 3)); q = gf(ok.astype("f4"), (2, 1)) + 1e-3; U = np.stack([gf(np.where(ok, u, 0), (2, 1)) / q for u in U])
        if t is None: t = learn(U, ok & np.repeat(np.repeat(G[:, a:b] == 3, 2, 0), 2, 1)); np.save(D + "/mend-template.npy", t); print("profile", t.round(0))
        d = np.where(ok, fit(U, t)[1], 0); d = gf(d, (1.5, 1.3)) / (gf(ok.astype("f4"), (1.5, 1.3)) + 1e-3); m = d[::2, ::2]; M[:, c:c + n] = np.where(np.isfinite(X[:, c:c + n, 0]), m[:, c - a:c - a + n], np.nan); m = np.concatenate([m, m[:, -1:]], 1); mm = M[:, c:c + n]; print(c + n, len(V.v) - 1, "pieces; moved by", np.nanpercentile(mm, [5, 25, 50, 75, 95]).round(1), "over 1 voxel", np.nanmean(abs(mm) > 1).round(2), flush=True); np.save(f, M)
        for e, H in F.items():
            y = m if e == "p1" else -m if e == "p2" else np.roll(m, 40, 0)
            for r in range(0, h * S, 1024): p = fine(X, r, c * S, 1024, n * S).reshape(-1, 3); g = fine(N, r, c * S, 1024, n * S).reshape(-1, 3); z = fine(y[..., None], r, (c - a) * S, 1024, n * S).reshape(-1, 1); o = np.isfinite(p[:, 0]); v = np.zeros(len(p), "f4"); v[o] = V.at(p[o] + g[o] * z[o]); H[r:r + 1024, c * S:(c + n) * S] = np.clip(np.rint(v), 0, 255).reshape(-1, n * S)
