"""meshjudge.py OUT MESHES.npz [--zmax Z]: a laid strip (surfmap.py's OUT.xyz.f4, .g.u8, .txt) against sheets that other teams followed by hand through the same scan (judges only): MESHES.npz holds NAME = float32 [h][w][3] z y x in voxels of the scan, -1 none, a node every 4 voxels.
Per sheet: how much of it the strip holds within --off (8) voxels of the sheets' normal, by grade; and whether it lies in one place there: a stiff placing (turn, shift, handed as found) is fitted by votes of node pairs, then each held node's miss on the strip; within 3 mm counts as the same place, else the whole-turn neighbours show as lumps of misses along the strip"""
import sys, numpy as np
from scipy.spatial import cKDTree
O, F = sys.argv[1:3]; ZM = float(sys.argv[sys.argv.index("--zmax") + 1]) if "--zmax" in sys.argv else 1e9; T = open(O + ".txt").read().split(); h, w = int(T[0]), int(T[1]); Q = float(T[4]); mm = Q * 2 * 9.362e-3
X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); M = np.load(F); B = {n: M[n] for n in M.files}; lo = np.min([b[b[..., 0] > 0].min(0) for b in B.values()], 0) / 2 - 4; hi = np.max([b[b[..., 0] > 0].max(0) for b in B.values()], 0) / 2 + 4; P, W = [], []
for a in range(0, w, 4000):
    x = np.asarray(X[:, a:a + 4000]); k = np.nonzero((np.asarray(G[:, a:a + 4000]) > 0) & ((x > lo) & (x < hi)).all(-1)); P.append(x[k]); W.append(np.stack([k[0], k[1] + a], 1))
P, W = np.concatenate(P), np.concatenate(W); print(len(P), "pixels of the strip near the sheets,", f"{mm:.4f} mm a pixel"); K = cKDTree(P); g = np.random.default_rng(7)
for n, b in B.items():
    i = np.stack(np.nonzero((b[..., 0] > 0) & (b[..., 0] < ZM)), 1); i = i[(i % 2 == 0).all(1)]; p = (b[i[:, 0], i[:, 1]] + .5) / 2; d, j = K.query(p, distance_upper_bound=8., workers=16); A = len(p) * (8 * 9.362e-4) ** 2; ok = np.isfinite(d); q = np.where(ok, d, 99)
    # the strip has a point every 4 cells: distance to its plane needs the neighbours; the nearest point within 3 cells and the normal part under 1 cell
    f = np.nonzero(ok)[0]; r, c = W[j[f]].T; e = lambda dr, dc: np.asarray(X[np.clip(r + dr, 0, h - 1), np.clip(c + dc, 0, w - 1)], "f8"); N = np.cross(e(1, 0) - e(-1, 0), e(0, 1) - e(0, -1)); N /= np.linalg.norm(N, axis=1, keepdims=True); so = ((p[f] - P[j[f]]) * N).sum(1); off = abs(so); print(n, 'signed way off the strip, voxels, 5 25 50 75 95 %:', np.round(2 * np.nanquantile(so, (.05, .25, .5, .75, .95)), 1), f'found within 16 voxels {np.isfinite(so).mean() * len(f) / len(p):.3f}'); on = np.isfinite(off) & (off < float(sys.argv[sys.argv.index('--off') + 1]) / 2 if '--off' in sys.argv else off < 4.); f, r, c, off = f[on], r[on], c[on], off[on]; gr = G[r, c]
    s = [(gr == v).sum() / len(p) for v in (3, 2, 1)]; u = i[f] * (4 * 9.362e-3); v = np.stack([r, c], 1) * mm   # both in mm
    if len(f) < 100: print(n, f"{A:.1f} cm2: hardly on the strip"); continue
    best = (0, None)
    for _ in range(4000):   # two nodes 3 to 25 mm apart whose distance is kept
        a, t = g.integers(len(f), size=2); du, dv = u[t] - u[a], v[t] - v[a]; L = np.hypot(*du)
        if not 3 < L < 25 or abs(np.hypot(*dv) / L - 1) > .1: continue
        for m in (1, -1):
            z = complex(*dv) / complex(du[0], m * du[1]); z /= abs(z); R = np.array([[z.real, -m * z.imag], [z.imag, m * z.real]]); k = g.integers(len(f), size=400); x = (np.hypot(*((u[k] - u[a]) @ R.T + v[a] - v[k]).T) < 3).mean()
            if x > best[0]: best = (x, (R, u[a], v[a], m))
    R, a, t, m = best[1]
    for _ in range(5):   # least squares on what fits
        y = (u - a) @ R.T + t; k = np.hypot(*(y - v).T) < 4; a, t = u[k].mean(0), v[k].mean(0); H = (u[k] - a).T @ (v[k] - t); V = np.linalg.svd(H); R = (V[0] @ V[2]).T
    y = v - ((u - a) @ R.T + t); miss = np.hypot(*y.T); print(f"{n}: {A:.1f} cm2 of sheet; on the strip {len(f) / len(p):.3f} (trusted {s[0]:.3f}, likely {s[1]:.3f}, bridged {s[2]:.3f}), off its surface by {np.median(off) * 2:.2f} voxels in the middle; the fit turns by {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.1f} degrees, det {np.linalg.det(R):.0f}, at column {t[1] / mm:.0f} ({t[1] / 10:.1f} cm)")
    for nm, kk in (("trusted", gr == 3), ("likely", gr == 2), ("bridged", gr == 1)):
        if kk.sum() < 20: continue
        z = miss[kk]; far = y[kk][z > 5]; l, c0 = np.unique(np.round(far[:, 1] / 10).astype(int), return_counts=True); o = np.argsort(-c0)[:5]; print(f"   {nm}: miss middle {np.median(z):.2f} mm, within 1 mm {(z < 1).mean():.3f}, 3 mm {(z < 3).mean():.3f}, 5 mm {(z < 5).mean():.3f}; elsewhere, cm along the strip: " + ", ".join(f"{l[q]:+d}: {c0[q] / kk.sum():.3f}" for q in o))
