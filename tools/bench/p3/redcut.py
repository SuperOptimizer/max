"""redcut.py OUT LAY.npz RAWURL PIC.png RANK ..: cuts through places of a laid sheet that two places of the scroll want (surfmap.py's OUT.two.u8), by size: the plane through the two contenders and the sheet's normal there, 5 mm wide: the scan, plain and with the patches that cross it: colour = place along the laid sheet (cm, a hue for each .5 cm round the red place), white = other turns; A, B the two"""
import sys, os, numpy as np, urllib.request, urllib.error, colorsys
from scipy.ndimage import label, map_coordinates
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
O, L, B, PIC = sys.argv[1:5]; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; C = 18.724e-4
t = np.fromfile(O + ".two.u8", "u1").reshape(h, w); s = t[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4).max((1, 3)) > 0; l, n = label(s, np.ones((3, 3))); a = np.bincount(l.ravel()) * 16 * (Q * C) ** 2; a[0] = 0; o = np.argsort(-a); Z = np.load(L); U, T, x, nn, pt = Z["U"].astype("f8"), Z["T"], Z["x"].astype("f8"), Z["n"].astype("f8"), Z["part"]; ut = cKDTree(U); xt = cKDTree(x); K = {}
def chunk(k):
    if k not in K:
        for _ in range(6):
            try: K[k] = np.frombuffer(urllib.request.urlopen(f"{B}/2/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(), "u1").reshape(128, 128, 128); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): K[k] = np.zeros((128,) * 3, "u1"); break
            except OSError: pass
    return K[k]
def scan(p): q = np.maximum(p * 2, 0).astype(int); k = q >> 7; key = (k[..., 0] << 20) + (k[..., 1] << 10) + k[..., 2]; v = np.zeros(key.shape, "u1"); [v.__setitem__(m, chunk((u >> 20, u >> 10 & 1023, u & 1023))[tuple((q[m] & 127).T)]) for u in np.unique(key).tolist() for m in [key == u]]; return v
S = 270; Zm = 3; tiles = []
for r in map(int, sys.argv[5:]):
    m = o[r]; yy, xx = np.nonzero(l == m); best = None
    for j in np.random.default_rng(0).permutation(len(yy))[:200]:   # the clearest pair: both far apart in the scroll but within one view
        c = np.array(ut.query_ball_point([(xx[j] * 4 + 2) * Q + u0, (yy[j] * 4 + 2) * Q + v0], 12.))
        if len(c) < 2: continue
        D = np.linalg.norm(x[c][:, None] - x[c][None], axis=2); D[D > 110] = 0; k = np.unravel_index(D.argmax(), D.shape)
        if best is None or D[k] > best[0]: best = (D[k], c[k[0]], c[k[1]])
    d, A, Bb = best; e1 = x[Bb] - x[A]; e1 /= np.linalg.norm(e1); e2 = nn[A] - (nn[A] @ e1) * e1
    if np.linalg.norm(e2) < .3: e2 = np.cross(e1, [1., 0, 0])   # the way across lies along the normal: take the plane that stands
    e2 /= np.linalg.norm(e2); e3 = np.cross(e1, e2); c0 = (x[A] + x[Bb]) / 2; g = (np.arange(S * 2) + .5) / 2 - S / 2; im = scan(c0 + g[:, None, None] * e2 + g[None, :, None] * e1); im = np.asarray(Image.fromarray(im).resize((S * Zm, S * Zm), Image.LANCZOS)).astype("f4"); im = np.clip((im - 40) / 130, 0, 1) * 255
    P = Image.fromarray(np.stack([im.astype("u1")] * 3, 2)); W = Image.new("RGB", (S * Zm * 2 + 6, S * Zm + 22)); W.paste(P, (0, 22)); d2 = ImageDraw.Draw(P); i = np.array(xt.query_ball_point(c0, S * .75)); q = x[i] - c0; i, q = i[abs(q @ e3) < 6], q[abs(q @ e3) < 6]; um = U[A, 0]
    for j, p in zip(i, q):
        dr = np.cross(nn[j], e3); f = np.linalg.norm(dr)
        if f < .3: continue
        dr /= f; X = np.array([p @ e1, p @ e2]) + S / 2; dv = np.array([dr @ e1, dr @ e2]) * 8; far = abs(T[j] - T[A]) > .45; du = (U[j, 0] - um) * C; col = (110, 110, 110) if far else tuple(int(255 * v) for v in colorsys.hsv_to_rgb((du / 3) % 1., 1, 1)); d2.line([tuple((X - dv) * Zm), tuple((X + dv) * Zm)], fill=col, width=1 if far else 4); nv = np.array([nn[j] @ e1, nn[j] @ e2]) * 4
        if not far: d2.line([tuple(X * Zm), tuple((X + nv) * Zm)], fill=col, width=2); 
        if not far and j % 3 == 0: d2.text(tuple((X + nv) * Zm), f"{du:+.1f}", fill=(255, 255, 255))
    for nm, k in (("A", A), ("B", Bb)): p = x[k] - c0; X = (np.array([p @ e1, p @ e2]) + S / 2) * Zm; d2.ellipse([X[0] - 9, X[1] - 9, X[0] + 9, X[1] + 9], outline=(255, 255, 255), width=2); d2.text((X[0] + 10, X[1] - 14), nm, fill=(255, 255, 0))
    W.paste(P, (S * Zm + 6, 22)); ImageDraw.Draw(W).text((6, 5), f"place {r}: {a[m]:.1f} cm2, {(w * Q + u0 - um) * C:.0f} cm from the outer end; view {S * C * 10:.1f} mm; A z y x {x[A].round()} T {T[A]:.2f}, B {x[Bb].round()} T {T[Bb]:.2f}, {d:.0f} cells apart; normals agree {nn[A] @ nn[Bb]:+.2f}", fill=(255, 255, 255)); tiles.append(W); print(r, round(a[m], 1), T[A], T[Bb], d, nn[A] @ nn[Bb])
F = Image.new("RGB", (tiles[0].width, sum(v.height for v in tiles))); y = 0
for v in tiles: F.paste(v, (0, y)); y += v.height
F.save(PIC)
