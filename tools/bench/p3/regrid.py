"""regrid.py OLD NEW SHEET.npz OUT.npz: a strip laid again keeps the rows and columns of the published one. A second solve of the plane slides along the sheet by some nodes; OLD (published) and NEW (surfmap.py's map of SHEET.npz) are maps of one grid (GRID=OLD.txt). Every 16 nodes of NEW: where does OLD have that point of the scan (on the same sheet, within 5 voxels across it)? That way, its median over 5 x 5 such places and smoothed over 32 nodes, is added to the patches' places U; then surfmap.py map with the same GRID.
regrid.py check OLD NEW: how far apart along the sheet and across it the nodes of one row and column lie
regrid.py test DIR: a sheet made up, wound in a spiral, laid twice, the second time slid along by 1.5 to 4 nodes and up by .5: is every patch put back?"""
import os, sys, numpy as np
from multiprocessing import Pool
from scipy import ndimage as nd
S = 16; q = lambda o, k, t, e: np.load(f"{o}.{k}.npy", "r") if os.path.exists(f"{o}.{k}.npy") else np.memmap(f"{o}.{k}.{t}", "u1" if t == "u8" else "f4", "r", shape=(H, W) + e)
def grid(o): return [float(v) for v in open(o + ".txt").read().split()]
def frame(X, r, c):   # the old map's two directions at r, c (cells a node) and its normal
    h, w = X.shape[:2]; a = X[np.minimum(r + 2, h - 1), c] - X[np.maximum(r - 2, 0), c]; b = X[r, np.minimum(c + 2, w - 1)] - X[r, np.maximum(c - 2, 0)]; a, b = a / 4, b / 4; n = np.cross(a, b); return a, b, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
def part(c0):
    m = 60; lo, hi = max(c0 - m, 0), min(c0 + 1024 + m, W); X = np.asarray(XO[:, lo:hi], "f4").copy(); X[~np.isfinite(X)] = 1e9; X[np.asarray(GO[:, lo:hi]) < 2] = 1e9
    r, c = np.meshgrid(np.arange(S // 2, H, S), np.arange(c0 + S // 2, min(c0 + 1024, W), S), indexing="ij"); sh = r.shape; r, c = r.ravel(), c.ravel(); P = np.asarray(XN[r, c], "f4"); ok = np.isfinite(P[:, 0]) & (np.asarray(GN[r, c]) > 1); P[~ok] = 0; R, C = r.copy(), c - lo; best = np.full(len(r), 1e9, "f4")
    for st, k in ((4, 12), (1, 4)):
        R0, C0 = R.copy(), C.copy(); best[:] = 1e9
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                y, x = np.clip(R0 + i * st, 0, H - 1), np.clip(C0 + j * st, 0, X.shape[1] - 1); d = ((X[y, x] - P) ** 2).sum(1); b = d < best; best[b] = d[b]; R[b] = y[b]; C[b] = x[b]
    a, b, n = frame(X, R, C); v = P - X[R, C]; A = (a * a).sum(1); B = (b * b).sum(1); G = (a * b).sum(1); u, w = (v * a).sum(1), (v * b).sum(1); t = np.maximum(A * B - G * G, 1e-6); y, x = (u * B - w * G) / t, (w * A - u * G) / t
    ok &= (best < 36) & (np.abs((v * n).sum(1)) < 2.5) & (np.abs(y) < 2) & (np.abs(x) < 2) & (A < 60) & (B < 60); D = np.stack([R + y - r, C + lo + x - c], 1).astype("f4"); D[~ok] = np.nan; return c0, D.reshape(sh + (2,))
def check(c0):
    s = (slice(None), slice(c0, c0 + 1024)); X, Y = np.asarray(XO[s], "f4"), np.asarray(XN[s], "f4"); k = (np.asarray(GO[s]) > 1) & (np.asarray(GN[s]) > 1); k[[0, 1, -1, -2]] = False; k[:, [0, 1, -1, -2]] = False; r, c = np.nonzero(k); a, b, n = frame(X, r, c); v = (Y[r, c] - X[r, c]) * 2; f = np.abs((v * n).sum(1)); return np.stack([np.sqrt(np.maximum((v * v).sum(1) - f * f, 0)), f], 1).astype("f4")
def test(D):   # the second map is drawn from the sheet itself, surfmap.py is not run
    import subprocess; h, w, me = 320, 4096, os.path.abspath(__file__); os.makedirs(D, exist_ok=True); slide = lambda c: 2.75 + 1.25 * np.sin(c / 600); a0, g = 600., 11 / (2 * np.pi)   # a spiral of 11 cells a turn, 4 cells a node
    def X(r, c): a = (np.sqrt(a0 * a0 + 2 * g * 4 * c) - a0) / g; R = a0 + g * a; return np.stack([r * 4., R * np.sin(a) + 2000, R * np.cos(a) + 2000], -1)
    r, c = np.meshgrid(np.arange(h) + 0., np.arange(w) + 0., indexing="ij"); rng = np.random.default_rng(1); u = np.stack([rng.uniform(0, w, 60000), rng.uniform(0, h, 60000)], 1)   # each patch's true place
    for n, y, x in (("old", r, c), ("new", r + .5, c + slide(c))): X(y, x).astype("f4").tofile(f"{D}/{n}.xyz.f4"); np.full((h, w), 3, "u1").tofile(f"{D}/{n}.g.u8"); open(f"{D}/{n}.txt", "w").write(f"{h} {w} 0.0 0.0 4.0\n")
    np.savez(D + "/sl.npz", U=u * 4); subprocess.run([sys.executable, me, D + "/old", D + "/new", D + "/sl.npz", D + "/out.npz"], check=True, env=os.environ | {"NP": "4"}); d = np.load(D + "/out.npz")["U"] / 4 - u; k = (u[:, 0] > 64) & (u[:, 0] < w - 64); e = np.hypot(d[k, 0] - slide(u[k, 0]), d[k, 1] - .5)
    print("off the true place by, nodes, 50 99 100 %:", np.percentile(e, [50, 99, 100]).round(3)); assert np.percentile(e, 99) < .1; print("REGRID TEST PASSED")
if __name__ == "__main__":
    if sys.argv[1] == "test": test(sys.argv[2]); raise SystemExit
    chk = sys.argv[1] == "check"; OLD, NEW = sys.argv[2:4] if chk else sys.argv[1:3]; H, W, OU, OV, Q = grid(NEW); H, W = int(H), int(W); XO, XN = (q(o, "xyz", "f4", (3,)) for o in (OLD, NEW)); GO, GN = (q(o, "g", "u8", ()) for o in (OLD, NEW)); assert XO.shape == XN.shape, (XO.shape, XN.shape)
    with Pool(int(os.environ.get("NP", 16))) as p: L = p.map(check if chk else part, range(0, W, 1024), 1)
    if chk:
        L = np.concatenate([v[::5] for v in L]); s = L[:, 1] < 5; print(f"{s.mean():.4f} of the ground both know lies on one sheet; there along it 10 50 90 99 %: {np.round(np.nanpercentile(L[s, 0], [10, 50, 90, 99]), 2)} voxels, across it {np.round(np.nanpercentile(L[s, 1], [10, 50, 90, 99]), 2)}", flush=True); raise SystemExit
    D = np.concatenate([d for _, d in sorted(L, key=lambda v: v[0])], 1); k = np.isfinite(D[..., 0]); print(f"{k.sum()} places of {np.sum([np.isfinite(XN[S // 2::S, S // 2::S, 0]).sum()])} found again; off by rows {np.nanpercentile(D[..., 0], [5, 50, 95]).round(2)}, columns {np.nanpercentile(D[..., 1], [5, 50, 95]).round(2)}", flush=True)
    pad = np.pad(D, ((2, 2), (2, 2), (0, 0)), constant_values=np.nan); w = np.lib.stride_tricks.sliding_window_view(pad, (5, 5), (0, 1)).reshape(D.shape[:2] + (2, 25))
    import warnings; warnings.simplefilter("ignore"); M = np.nanmedian(w, 3); M[k.astype("f4") * 0 + nd.uniform_filter(k.astype("f4"), 5) < .2] = np.nan
    F = np.zeros_like(D); left = np.ones(D.shape[:2], bool)
    for g in (2, 6, 20, 80, 1e3):   # the nearest places first, wider where there is none
        o = np.isfinite(M[..., 0]); t = nd.gaussian_filter(o.astype("f8"), min(g, 400), truncate=3); f = np.stack([nd.gaussian_filter(np.where(o, M[..., i], 0).astype("f8"), min(g, 400), truncate=3) for i in (0, 1)], 2) / np.maximum(t, 1e-9)[..., None]; new = left & (t > .05 if g < 1e3 else left); F[new] = f[new]; left &= ~new
        if not left.any(): break
    Z = dict(np.load(sys.argv[3])); U = Z["U"]; c, r = (U[:, 0] - OU) / Q, (U[:, 1] - OV) / Q; at = np.stack([(r - S // 2) / S, (c - S // 2) / S]); d = [nd.map_coordinates(F[..., i], at, order=1, mode="nearest") for i in (0, 1)]; Z["U"] = np.stack([U[:, 0] + d[1] * Q, U[:, 1] + d[0] * Q], 1).astype(U.dtype); np.savez(sys.argv[4], **Z); print("U moved by, nodes:", np.percentile(np.hypot(*d), [5, 50, 95]).round(2), "steepest", float(np.abs(np.diff(F, axis=1)).max() / S), flush=True)
