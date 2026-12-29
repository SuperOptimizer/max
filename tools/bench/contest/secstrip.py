"""secstrip.py OUT RAW3 Z OUT.jpg [Y0 Y1 X0 X1 in level-0 voxels] [--turns LAY.npz EVERY: only each EVERY-th turn, broad, in a colour of its own]: one section of the scan (cells of two voxels, the chunks lay.sh fetched or halve.py made) with the laid strip drawn in: every point of the strip within 1.5 voxels x 2 of the plane, white trusted, orange likely, blue bridged"""
import sys, os, glob, numpy as np
from PIL import Image
TU = sys.argv[sys.argv.index('--turns') + 1:][:2] if '--turns' in sys.argv else None; sys.argv = sys.argv[:sys.argv.index('--turns')] if TU else sys.argv; O, R, z, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; h, w = (int(v) for v in open(O + ".txt").read().split()[:2])
X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); P, C, I = [], [], []
for r in range(0, h, 64):
    a = np.asarray(X[r:r + 64]); m = abs(2 * a[..., 0] - .5 - z) < 3; P.append(a[m][:, 1:] * 2 - .5); C.append(np.asarray(G[r:r + 64])[m]); I.append(np.argwhere(m) + [r, 0])
P, C, I = np.concatenate(P), np.concatenate(C), np.concatenate(I); b = [int(v) for v in sys.argv[5:9]] or [int(P[:, 0].min()) - 100, int(P[:, 0].max()) + 100, int(P[:, 1].min()) - 100, int(P[:, 1].max()) + 100]
n = 128; iz = z // 2; y0, x0 = max(b[0], 0) // 2, max(b[2], 0) // 2; H, W = (b[1] - b[0]) // 2 + 1, (b[3] - b[2]) // 2 + 1; im = np.zeros((H, W), "f4")
for cy in range(y0 // n, (y0 + H) // n + 1):
    for cx in range(x0 // n, (x0 + W) // n + 1):
        f = f"{R}/{iz // n}_{cy}_{cx}"
        if not os.path.exists(f) or os.path.getsize(f) != n ** 3: continue
        c = np.fromfile(f, "u1").reshape(n, n, n)[iz % n]; ys, xs = max(cy * n, y0), max(cx * n, x0); ye, xe = min(cy * n + n, y0 + H), min(cx * n + n, x0 + W); im[ys - y0:ye - y0, xs - x0:xe - x0] = c[ys - cy * n:ye - cy * n, xs - cx * n:xe - cx * n]
s = max(1, round(3200 / max(H, W))); v = np.clip((im - 40) * 1.5, 0, 200).astype("u1"); v = np.asarray(Image.fromarray(v).resize((W * s, H * s), Image.BICUBIC)); v = np.stack([v] * 3, -1).copy()
q = np.round((P - [y0 * 2, x0 * 2]) / 2 * s).astype(int); k = (q >= 0).all(1) & (q[:, 0] < H * s) & (q[:, 1] < W * s); q, C, I = q[k], C[k], I[k]
if TU:
    from scipy.spatial import cKDTree; import colorsys
    Z = np.load(TU[0]); l = Z["leaf"] == 0; u0, v0, Q = (float(v) for v in open(O + ".txt").read().split()[2:5]); d, j = cKDTree((Z["U"][l] - [u0, v0]) / Q).query(I[:, ::-1]); T = Z["T"][l][j]; n = np.floor(T).astype(int); ev = int(TU[1]); k = (n % ev == 0) & (d < 8) & (C >= 2); v = (v * .75).astype("u1")
    for m in np.unique(n[k]):
        e = q[k & (n == m)]; col = [int(255 * c) for c in colorsys.hsv_to_rgb((m // ev * .381966) % 1, .85, 1)]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1): v[np.clip(e[:, 0] + dy, 0, len(v) - 1), np.clip(e[:, 1] + dx, 0, v.shape[1] - 1)] = col
else:
  for g, col in ((1, (70, 120, 255)), (2, (255, 150, 40)), (3, (255, 255, 255))): v[tuple(q[C == g].T)] = col
Image.fromarray(v).save(F, quality=88); print(F, v.shape, "chunks", R, "points", len(q), "by grade", [int((C == g).sum()) for g in (1, 2, 3)])
