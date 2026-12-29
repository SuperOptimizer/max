"""floor.py TILEDIR SYNC.tsv FIELD.npy ZA UMB FITZARR Z: turns lost and added in 45-voxel windows along rays INSIDE single tiles, against the fit field's density: the tile's own phase (no stitching: the floor of the
measure) and the solved field on the very same windows"""
import numpy as np, glob, subprocess, os, sys
td, sy, f, za, umb, fit, Z = sys.argv[1:]; za, Z = int(za), int(Z); UW = os.environ.get("UW", "./uw"); SD = int(os.environ.get('SIDE', 192)); H = SD // 2; N = H ** 3; CE = 2; L = [l.split() for g in glob.glob(td + "/*.tsv") for l in open(g) if l[0].isdigit()]; pos = {int(a[0]): tuple(map(int, a[4:7])) for a in L}
sg = {int(a): int(b) for a, b, c in (l.split() for l in open(sy) if l[0].isdigit())}; U = np.loadtxt(umb); T = {}; rng = np.random.default_rng(1); q = Z // 2 * 2
for k in ("sp", "t1", "t2", "t5", "pc", "ps"):
    subprocess.run([UW, "box", f"{fit}/{k}", str(q // 2), "0", "0", "1", "5301", "5301", "fl.box"], check=True, stdout=subprocess.DEVNULL); T[k] = np.fromfile("fl.box", np.uint8).reshape(5301, 5301).astype(np.float32)
os.remove("fl.box"); F = np.load(f, mmap_mode="r"); S = np.array(F[round((q - za) / 8)]); NT, NR = S.shape; cy, cx = (np.interp(q, U[:, 0], U[:, k]) for k in (1, 2)); o = []
ids = [i for i in pos if pos[i][0] + 20 <= q < pos[i][0] + SD - 20 and i in sg]; ids = rng.choice(ids, min(1200, len(ids)), replace=False); t = np.arange(0, 45.1, 1.5)
for i in ids:
    z, y, x = pos[i]; b = np.fromfile(f"{td}/t{i:07d}.bin", np.uint8); p = b[:2 * N].view(np.int16).reshape(H, H, H)[int((q - z) / CE)] / 2048.; m = b[3 * N:].reshape(H, H, H)[int((q - z) / CE)] > 0
    a = rng.uniform(8, SD - 8, (120, 2)); Y, X = y + a[:, 0] - cy, x + a[:, 1] - cx; R = np.hypot(Y, X); uy, ux = Y / R, X / R; py, px = (a[:, 0:1] + uy[:, None] * t) / CE, (a[:, 1:] + ux[:, None] * t) / CE; ok = (R > 100) & (R < 5300) & (py.min(1) > 2) & (px.min(1) > 2) & (py.max(1) < H - 3) & (px.max(1) < H - 3)
    if not ok.any(): continue
    py, px, uy, ux, R, Y, X = py[ok], px[ok], uy[ok], ux[ok], R[ok], Y[ok], X[ok]; iy, ix = np.rint(py).astype(int), np.rint(px).astype(int); ok = m[iy, ix].all(1); c = np.exp(2j * np.pi * p); fy, fx = np.floor(py).astype(int), np.floor(px).astype(int); wy, wx = py - fy, px - fx
    v = np.angle((1 - wy) * ((1 - wx) * c[fy, fx] + wx * c[fy, fx + 1]) + wy * ((1 - wx) * c[fy + 1, fx] + wx * c[fy + 1, fx + 1])) / 2 / np.pi; d = np.diff(v, axis=1); d -= np.rint(d); own = d.sum(1) * sg[i]
    gy, gx = np.clip(np.rint((y + iy * CE) / 2).astype(int), 0, 5300), np.clip(np.rint((x + ix * CE) / 2).astype(int), 0, 5300); s = T["sp"][gy, gx]; ok &= (s > 0).all(1); n = np.sqrt(np.clip(uy[:, None] ** 2 * T["t1"][gy, gx] / 255 + ux[:, None] ** 2 * T["t2"][gy, gx] / 255 + 2 * (uy * ux)[:, None] * (T["t5"][gy, gx] / 255 - .5), 0, 1)); ref = (4 / np.maximum(s, 1) * n).mean(1) * 45
    j = np.rint(np.mod(np.arctan2(Y, X), 2 * np.pi) / 2 / np.pi * NT).astype(int) % NT; fld = S[j, np.clip(np.rint((R + 45) / 3).astype(int), 0, NR - 1)] - S[j, np.rint(R / 3).astype(int)]; ok &= ref > .5
    o.append(np.stack([R, own, ref, np.nan_to_num(fld), np.hypot(T['pc'][gy, gx] - 128, T['ps'][gy, gx] - 128).mean(1) / 127], 1)[ok])
O = np.concatenate(o); s = np.sign(np.median(O[:, 1])); O[:, 1] *= s; print(len(O), "windows in", len(ids), "tiles; sign", s)
for a, b in ((100, 5300), (100, 1000), (1000, 2000), (2000, 3000), (3000, 5300)):
    w = (O[:, 0] >= a) & (O[:, 0] < b); g = lambda c, r: f"p50 {np.median(O[w, c] / O[w, r]):.3f} lost {(O[w, c] / O[w, r] < .75).mean():.3f} added {(O[w, c] / O[w, r] > 1.25).mean():.3f}"; h = w & (O[:, 1] > .5); print(f"r {a}-{b} n {w.sum()}: tile/ref {g(1, 2)} | field/ref {g(3, 2)} | field/tile p50 {np.median(O[h, 3] / O[h, 1]):.3f} lost {(O[h, 3] / O[h, 1] < .75).mean():.3f} added {(O[h, 3] / O[h, 1] > 1.25).mean():.3f}; tile's phase running inwards {(O[w, 1] < 0).mean():.3f}")

print("by how sure the fit field is of its own phase (mean length of its cos, sin along the window)")
for a, b in ((0, .1), (.1, .2), (.2, .35), (.35, .5), (.5, 2)):
    w = (O[:, 4] >= a) & (O[:, 4] < b); g = lambda c, r: f"p50 {np.median(O[w, c] / O[w, r]):.3f} lost {(O[w, c] / O[w, r] < .75).mean():.3f} added {(O[w, c] / O[w, r] > 1.25).mean():.3f}"
    if w.sum() > 100: print(f"{a}-{b}: {w.mean():.3f} of windows, median r {np.median(O[w, 0]):.0f}: tile/ref {g(1, 2)} | field/ref {g(3, 2)}")
