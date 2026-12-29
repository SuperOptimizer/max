"""seen.py UW ZARR SHT OUT [CUTS 4] [SHEETS 4]: pictures to judge a set by eye: OUT-cut-Z.jpg, whole sections at a third of the size with the sheets drawn on the scan; OUT-sheet-N.jpg, the largest sheets as the scan looks on them (mean of 5 voxels, a quarter of the size) 6 voxels before, on and 6 behind the surface: fibres that run on unbroken say that it is one sheet"""
import sys, os, json, subprocess, numpy as np; from PIL import Image; from scipy import ndimage as I; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tops import read
uw, Z, sht, out = sys.argv[1:5]; nc, ns = (int(v) for v in (sys.argv[5:7] + ["4", "4"][len(sys.argv) - 5:])[:2]); sh = json.load(open(Z + "/zarr.json"))["shape"]; z0, nz, nx, S = read(sht); S.sort(key=lambda s: -len(s[1])); COL = np.array([(255, 60, 60), (70, 220, 70), (80, 140, 255), (255, 200, 40), (230, 80, 230), (60, 220, 220)])
def box(o, n):
    f = out + ".u8"; subprocess.run([uw, "box", Z, *map(str, o), *map(str, n), f], check=True, stdout=subprocess.DEVNULL); a = np.fromfile(f, "u1").reshape(n); os.remove(f); return a
def norm(a, m): l, h = np.percentile(a[m], (1, 99)) if m.any() else (0, 1); return np.where(m, np.clip((a - l) / max(h - l, 1), 0, 1) * 255, 0)
for q in range(1, nc + 1):
    i = nz * q // (nc + 1); z = z0 + 4 * i; a = box((z, 0, 0), (1, sh[1], sh[2]))[0].astype("f4"); h, w = a.shape[0] // 3, a.shape[1] // 3; a = a[:3 * h, :3 * w].reshape(h, 3, w, 3).mean((1, 3)); g = norm(a, a > 0); R = np.stack([g] * 3, -1).astype("u1")
    for k, s in enumerate(S):
        m = s[1] == i; y, x = (s[3][m] / 3).astype(int), (s[2][m] * 4 // 3).astype(int); u = (y >= 0) & (y < h) & (x >= 0) & (x < w - 1); R[y[u], x[u]] = R[y[u], x[u] + 1] = COL[k % 6]
    Image.fromarray(R).save(f"{out}-cut-{z:05d}.jpg", quality=88)
for k, s in enumerate(S[:ns]):
    i0, i1, j0, j1 = s[1].min(), s[1].max() + 1, s[2].min(), s[2].max() + 1; Y = np.full((i1 - i0, j1 - j0), np.nan, "f4"); Y[s[1] - i0, s[2] - j0] = s[3]; g = np.isfinite(Y); idx = I.distance_transform_edt(~g, return_distances=False, return_indices=True); C = I.gaussian_filter(Y[tuple(idx)], 1); P = [np.zeros(Y.shape, "f4") for _ in range(3)]
    for r in range(0, i1 - i0, 48):
        e = min(r + 48, i1 - i0); lo, hi = int(max(C[r:e][g[r:e]].min() - 12, 0)) if g[r:e].any() else 0, int(min(C[r:e][g[r:e]].max() + 13, sh[1])) if g[r:e].any() else 1; x0 = 4 * j0; X = np.arange(4 * j0, min(4 * j1, sh[2])); V = box((z0 + 4 * (i0 + r), lo, x0), (min(4 * (e - r), sh[0] - z0 - 4 * (i0 + r)), hi - lo, len(X)))
        for q, o in enumerate((-6, 0, 6)):   # each line and column of the grid: 4 x 4 voxels meaned
            for d in range(-2, 3):
                for a in range(V.shape[0]): c = np.clip(np.rint(C[r + a // 4, (X - x0) // 4] + o + d - lo).astype(int), 0, V.shape[1] - 1); np.add.at(P[q][r + a // 4], (X - x0) // 4, V[a, c, X - x0] / 80.)
    Image.fromarray(np.concatenate([np.pad(norm(p, g), ((0, 6), (0, 0))) for p in P], 0).astype("u1")).save(f"{out}-sheet-{k}.jpg", quality=90); print(f"sheet {k}: {len(s[1]) * 16 * (float(os.environ.get("UM", 8.139)) * 1e-4) ** 2:.1f} cm2, z {z0 + 4 * i0} .. {z0 + 4 * i1}, x {4 * j0} .. {4 * j1}, mean y {np.nanmean(Y):.0f}")
