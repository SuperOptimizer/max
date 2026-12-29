"""lines.py TILES BOXES: where does the net's band stand high, seen from the labels' line? 15 points across the sheet, by the labels' turn. TILES/*s1447 folders of bignet tiles (i16 list, .bin), BOXES the npz of the same names"""
import numpy as np, glob, os, sys
from scipy.ndimage import map_coordinates, uniform_filter
O = []
for d in sorted(glob.glob(sys.argv[1] + "/*-s*")):
    b = os.path.basename(d); z = np.load(glob.glob(f"{sys.argv[2]}/**/{b}.npz", recursive=True)[0]); n = z["ph"].shape[0]; ph = z["ph"] / 512.; P = np.where((z["ph"] > -32768) & (z["see"] > 31), ph, np.nan).astype("f4"); ct = z["ct"].astype("f4"); B = np.full((n,) * 3, np.nan, "f4"); T = B.copy()
    for l in open(glob.glob(d + "/*.tsv")[0]):
        if l[0] == "#": continue
        v = l.split("\t"); o = [int(x) // 2 for x in v[4:7]]; a = np.fromfile(f"{d}/t{int(v[0]):07d}.bin", "u1"); h = 64; s = tuple(slice(x + 8, x + 56) for x in o); c = np.s_[8:56, 8:56, 8:56]; B[s] = a[2 * h ** 3:3 * h ** 3].reshape(h, h, h)[c] / 255.
    g = np.stack([(np.roll(P, -1, x) - np.roll(P, 1, x)) / 2 for x in range(3)], -1); l = np.linalg.norm(g, axis=-1); f = P - np.rint(P); k = np.isfinite(l) & (l > .02) & (l < .2) & (abs(f) < .06); k[:4] = k[-4:] = False; c = np.argwhere(k); c = c[np.random.default_rng(1).permutation(len(c))[:20000]]; q = tuple(c.T); u = g[q] / l[q][:, None] ** 2; x = np.linspace(-.35, .35, 15); y = (c[:, None] + (x[None] - f[q][:, None])[..., None] * u[:, None]).reshape(-1, 3).T
    M, C = (map_coordinates(v, y, order=1, mode="constant", cval=np.nan).reshape(-1, 15) for v in (np.nan_to_num(B, nan=-9), ct)); ok = np.isfinite(M).all(1) & (M.min(1) >= 0) & np.isfinite(C).all(1); M, C = M[ok], C[ok]; m = abs(x[M.argmax(1)]); 
    print(b, len(M), "places on the labels' line; band there", M[:, 7].mean().round(3), "highest within .35", M.max(1).mean().round(3), "mean everywhere", np.nanmean(B).round(3), "| its highest within .15 of the line:", (m < .151).mean().round(3), "(chance .47); the scan's brightest:", (abs(x[C.argmax(1)]) < .151).mean().round(3), "| profile", M.mean(0).round(2).tolist())
