"""pair.py CT/0 UW OUT BEFORE AFTER A B ZA ZB: where sheet A (the upper) and B of the set BEFORE lie in the wrong order most in z ZA .. ZB: that slice of the CT with the two sheets of both sets, one over the other
(the sheets must have the same names in both): lines as segmented, thick dots filled; the others grey"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from look import box
from draw import rd
from PIL import Image, ImageDraw
import glob
ct, uw, out, s0, s1, a, b = sys.argv[1:8]; za, zb = map(int, sys.argv[8:10]); G = lambda s, n: [rd(f"{s}/{n}/{c}.tif") for c in "xyz"] + [rd(f"{s}/{n}/filled.png")]
def hm(P): m = np.full((3000, 1400), np.nan, np.float32); X, Y, Z, F = P; v = Z > 0; m[(Z[v] / 4).astype(int), (X[v] / 4).astype(int)] = Y[v]; return m
A, B = hm(G(s0, a)), hm(G(s0, b)); bad = (B - A) < -3; bad[:za // 4] = 0; bad[zb // 4:] = 0; r = np.convolve(bad.sum(1), np.ones(5), "same").argmax(); c = np.flatnonzero(bad[r - 2:r + 3].any(0)); z = int(r * 4 + 2); x = int(np.median(c) * 4); y = int(np.nanmedian(A[r - 2:r + 3][:, c])); W, H, s = 420, 200, 4; x0, y0 = x - W // 2, y - H // 2; print(a, b, "z", z, "x", x, "y", y, "wrong lines there", int(bad[r].sum()), "over all of the range", int(bad.sum()))
im = np.repeat(np.repeat(np.clip((box(uw, ct, z, y0, x0, 1, H, W)[0].astype(int) - 50) * 1.3, 0, 230).astype(np.uint8), s, 0), s, 1); T = []
for t, S in (("before", s0), ("after", s1)):
    I = Image.fromarray(np.stack([im] * 3, -1)); D = ImageDraw.Draw(I)
    for n in sorted([os.path.basename(q) for q in glob.glob(S + "/s[0-9]*")], key=lambda n: n in (a, b)):
        X, Y, Z, F = G(S, n); v = Z > 0; m = v[:-1] & v[1:] & ((Z[:-1] <= z) != (Z[1:] <= z)); r_, c_ = np.nonzero(m); f = (z - Z[r_, c_]) / (Z[r_ + 1, c_] - Z[r_, c_]); xx = ((1 - f) * X[r_, c_] + f * X[r_ + 1, c_] - x0) * s; yy = ((1 - f) * Y[r_, c_] + f * Y[r_ + 1, c_] - y0) * s; g = F[r_, c_] == 90; k = (xx > 0) & (xx < W * s) & (yy > 0) & (yy < H * s); col = {a: (255, 70, 70), b: (80, 200, 255)}.get(n, (150, 150, 150)); w = 2.6 if n in (a, b) else 1
        for u, w_, q in zip(xx[k], yy[k], g[k]): D.ellipse((u - w * (1 if q else 2), w_ - w * (1 if q else 2), u + w * (1 if q else 2), w_ + w * (1 if q else 2)), fill=col if q else None, outline=col)
    D.rectangle((0, 0, 620, 15), fill=(0, 0, 0)); D.text((4, 2), f"{t}: z {z}, red {a}, blue {b}; full dots segmented, rings filled, grey other sheets", fill="white"); T.append(np.asarray(I))
Image.fromarray(np.concatenate([T[0], np.full((8, T[0].shape[1], 3), 255, np.uint8), T[1]], 0)).save(out)
