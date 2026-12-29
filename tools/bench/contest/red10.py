"""red10.py MAP CT OUT SEED N [which, 0,3,..]: N red places of a public strip chosen by lot (every red point the same chance), each as a section of the scan at its height: left the scan, right the laid surface's lines, a colour for each run of the strip, red points white. CT "-": only the boxes of the scan that it needs"""
import sys, os, subprocess, numpy as np
from PIL import Image, ImageDraw
M, CT, O, SEED, NN = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); X = np.load(M + ".xyz.npy", mmap_mode="r"); T = np.load(M + ".two.npy", mmap_mode="r"); G = np.load(M + ".g.npy", mmap_mode="r"); h, w = G.shape
R = np.argwhere(np.asarray(T) > 0); mm2 = (8 * float(os.environ.get('UM', 9.362)) * 1e-3) ** 2 / 100; print(h, w, "red points", len(R), round(len(R) * mm2, 1), "cm2"); r = np.random.default_rng(SEED).choice(len(R), NN, replace=False); P = R[np.sort(r)]; Q = list(map(int, sys.argv[6].split(','))) if len(sys.argv) > 6 else range(NN); P = P[list(Q)]; NN = len(P)
C = np.array([X[a, b] for a, b in P], "f8") * 2 - .5; H = 150
if CT == "-": print("\n".join("BOX " + ",".join(str(max(0, int(v) + d)) for v, d in list(zip(c, (-4, -H - 10, -H - 10))) + list(zip(c, (6, H + 10, H + 10)))) for c in C)); sys.exit()
hits = [[] for _ in P]
for s in range(0, w, 4096):
    x = np.asarray(X[:, s:s + 4096]) * 2 - .5; g = np.asarray(G[:, s:s + 4096]); t = np.asarray(T[:, s:s + 4096])
    for i, c in enumerate(C):
        m = (np.abs(x[..., 0] - c[0]) <= 4.2) & (np.abs(x[..., 1] - c[1]) < H + 20) & (np.abs(x[..., 2] - c[2]) < H + 20) & (g > 0)
        if m.any(): a, b = np.nonzero(m); hits[i].append(np.column_stack([a, b + s, x[a, b, 1], x[a, b, 2], g[a, b], t[a, b] > 0]))
col = [(255, 80, 80), (80, 200, 255), (255, 220, 60), (120, 255, 120), (255, 130, 255), (255, 160, 60), (150, 160, 255), (60, 230, 200)]; k = 4; F = []
for i, c in enumerate(C):
    z, y, x = np.round(c).astype(int); f = "/dev/shm/red10.u8"; n = 2 * H; subprocess.check_call(["/root/bin/vcbox", CT + "/0", *map(str, (z, y - H, x - H, 1, n, n)), f, "8"]); v = np.fromfile(f, "u1").reshape(n, n); os.remove(f)
    a = np.concatenate(hits[i]); a = a[np.argsort(a[:, 1])]; run = np.cumsum(np.r_[0, np.diff(a[:, 1]) > 60]); im = Image.fromarray(v).resize((n * k, n * k), Image.BICUBIC).convert("RGB"); im2 = im.copy(); d = ImageDraw.Draw(im2); L = []
    for q in range(run[-1] + 1):
        b = a[run == q]; L.append((int(b[:, 1].min()), int(b[:, 1].max()), len(b), round(float((b[:, 4] > 1).mean()), 2), round(float(b[:, 5].mean()), 2)))
        for u in b:
            p = ((u[3] - x + H) * k, (u[2] - y + H) * k); s = 5 if u[5] else 3; cc = col[q % 8] if u[4] > 1 else tuple(v_ // 2 for v_ in col[q % 8]); d.ellipse((p[0] - s, p[1] - s, p[0] + s, p[1] + s), fill=cc, outline=(255, 255, 255) if u[5] else None)
    d.ellipse((H * k - 16, H * k - 16, H * k + 16, H * k + 16), outline=(255, 0, 0), width=2); d.text((6, 6), f"{i} row {P[i][0]} col {P[i][1]} z {z} y {y} x {x}", fill=(255, 255, 0)); F.append(np.concatenate([np.asarray(im), np.zeros((n * k, 6, 3), "u1"), np.asarray(im2)], 1)); print(i, P[i], (z, y, x), "grade", int(G[tuple(P[i])]), "runs (col from, to, points, followed, red):", L)
for i in range(0, NN, 2): Image.fromarray(np.concatenate(F[i:i + 2], 0)).save(f"{O}-{i // 2}.jpg", quality=88)
