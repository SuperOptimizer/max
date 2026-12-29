# slice.py DIR OUT.png [Z ..]: slices across the scroll, after `geocheck.py geo DIR`. Left the written face (green as it should look, red the other way: folds, yellow marked SIDE: mirrored), right the turn (colours come round every 12), the ring is the core. Without Z: the four heights with the most SIDE
import sys, numpy as np
from PIL import Image, ImageDraw
D = sys.argv[1]; h, w, _ = map(int, open(D + "/dim.txt").read().split()); m = lambda n, t, s: np.memmap(D + "/" + n, t, "r", shape=s); F, T, G, X = m("imp.u32", "<u4", (h, w)), m("turn.f4", "<f4", (h, w)), m("g.u8", "u1", (h, w)), m("xyz.i4", "<i4", (h, w, 3)); C = np.memmap(D + "/core.f4", "<f4", "r").reshape(-1, 2); S = 900; out = [np.zeros((1, 2 * S, 3), 'u1')]
import colorsys; top = 16 + max(int(np.asarray(X[r, ::7, 1:])[np.asarray(G[r, ::7]) > 0].max(initial=0)) for r in range(0, h, 16)) / 16; pal = np.array([[int(255 * v) for v in colorsys.hsv_to_rgb(i / 12, .9, 1)] for i in range(12)], "u1")
rz = np.array([np.median(np.asarray(X[r, ::7, 0])[np.asarray(G[r, ::7]) > 0]) / 16 if (np.asarray(G[r, ::7]) > 0).any() else -1e9 for r in range(0, h, 8)])
Z = list(map(float, sys.argv[3:]))
if not Z:
    n = np.zeros(200, int)
    for a in range(0, h, 64): y, u = np.nonzero(np.asarray(F[a:a + 64]) & 4096); n += np.bincount(np.clip(np.asarray(X[a:a + 64])[y, u, 0] // 16 // 256, 0, 199), minlength=200)
    Z = sorted(256. * i + 128 for i in np.argsort(-n)[:4] if n[i])
for zp in Z:
    A = np.zeros((S, 2 * S, 3), "u1"); cy, cx = C[int(zp)]; q = top / S; tab = {}
    rows = np.nonzero(abs(rz - zp) < 1500)[0] * 8; lo, hi = max(1, rows.min()), min(h - 1, rows.max() + 8)
    for a in range(lo, hi, 64):
        b = min(hi, a + 64); x = np.asarray(X[a - 1:b + 1]).astype("f4") / 16; g = np.asarray(G[a - 1:b + 1]); k = np.zeros(g.shape, bool); k[1:-1, 1:-1] = (abs(x[1:-1, 1:-1, 0] - zp) < 4.5) & (g[1:-1, 1:-1] > 0) & (g[1:-1, 2:] > 0) & (g[1:-1, :-2] > 0) & (g[2:, 1:-1] > 0) & (g[:-2, 1:-1] > 0); yy, uu = np.nonzero(k)
        if not len(yy): continue
        n = np.cross(x[yy, uu + 1] - x[yy, uu - 1], x[yy + 1, uu] - x[yy - 1, uu]); y, xx = x[yy, uu, 1] - cy, x[yy, uu, 2] - cx; R = np.hypot(y, xx); s = (n[:, 1] * y + n[:, 2] * xx) / np.maximum(R * np.linalg.norm(n, axis=1), 1e-6); t = np.asarray(T[a - 1:b + 1])[yy, uu]; py, px = (x[yy, uu, 1] / q).astype(int), (x[yy, uu, 2] / q).astype(int); ok = (py >= 0) & (py < S) & (px >= 0) & (px < S)
        A[py[ok], px[ok]] = np.where((s[ok] > 0)[:, None], [40, 200, 80], [255, 50, 50]); sd = (np.asarray(F[a - 1:b + 1])[yy, uu] & 4096) > 0; A[py[ok & sd], px[ok & sd]] = [255, 240, 0]; tab["side"] = tab.get("side", 0) + int(sd.sum()); A[py[ok], px[ok] + S] = pal[np.floor(np.nan_to_num(t[ok])).astype(int) % 12]
        for i, v in enumerate((s < -.3, s < 0, s >= 0)): tab[i] = tab.get(i, 0) + int(v.sum())
    im = Image.fromarray(A); d = ImageDraw.Draw(im); [d.ellipse([cx / q + o - 4, cy / q - 4, cx / q + o + 4, cy / q + 4], outline="white") for o in (0, S)]; d.text((8, 8), f"z {zp:.0f}  inwards {tab[1]}, clearly {tab[0]}, outwards {tab[2]}", fill="white"); out.append(np.asarray(im)); print(zp, tab, flush=True)
Image.fromarray(np.concatenate(out)).save(sys.argv[2])
