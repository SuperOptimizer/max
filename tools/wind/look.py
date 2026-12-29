"""look.py OUT.jpg BOX ..: boxes as pictures, to see by eye whether the labels follow the sheets: the middle slice across the scroll of each box, grey, and over its right half the cells on a sheet's middle, coloured by the turn (six colours in turn; two neighbours of one colour or a jump along a sheet is a fault). Four boxes a row"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
C = np.array([[255, 60, 60], [60, 220, 60], [80, 140, 255], [255, 220, 0], [255, 80, 255], [0, 230, 230]], "u1"); R = []
for b in sys.argv[2:]:
    T = dict(l.split(" ", 1) for l in open(b + "/box.txt").read().splitlines() if " " in l); n = int(T["n"].split()[0]); c = n // 4; z = c // 2
    g = np.fromfile(b + "/ct.u8", "u1", n * n, offset=n * n * (4 * z)).reshape(n, n)[::2, ::2]; I = np.repeat(g[..., None], 3, 2)
    p = np.fromfile(b + "/ph.f32", "f4", c * c, offset=4 * c * c * z).reshape(c, c); s = np.fromfile(b + "/see.u8", "u1", c * c, offset=c * c * z).reshape(c, c); k = np.isfinite(p) & (s > 0) & (np.abs(p - np.rint(np.nan_to_num(p))) < .1); k[:, :c // 2] = 0; col = C[(np.rint(np.nan_to_num(p)).astype(int) % 6)]
    k, col = (np.repeat(np.repeat(x, 2, 0), 2, 1) for x in (k, col)); I[k] = (I[k] * .25 + col[k] * .75).astype("u1"); I = Image.fromarray(I).resize((512, 512)); ImageDraw.Draw(I).text((4, 4), os.path.basename(b) + " " + T.get("place", ""), fill=(255, 255, 255)); R.append(np.asarray(I))
while len(R) % 4: R.append(np.zeros((512, 512, 3), "u1"))
Image.fromarray(np.vstack([np.hstack(R[i:i + 4]) for i in range(0, len(R), 4)])).save(sys.argv[1], quality=85)
