"""cutseg.py MESHDIR/SEGMENT OUT PREFIX [ROWS (all) or A:B] [COLS A:B] [SIZE (400)] [UM (7.91)] [MASK.npy]: a long public segment cut into pieces of at most SIZE x SIZE nodes for fragrun.py: OUT/sNNN with x, y, z tif and meta.json, OUT/sheets.tsv (area in cm2 in the fifth column), OUT/pieces.tsv (piece, segment, first row, first col). MASK (segmask.py): nodes to leave out"""
import json, os, sys
import numpy as np, tifffile
from PIL import Image
M, O, P = sys.argv[1:4]; a = sys.argv[4:] + [None] * 5; r = lambda s, n: (0, n) if s in (None, "all") else tuple(min(int(v), n) for v in s.split(":")); T = [tifffile.imread(f"{M}/{c}.tif") for c in "xyz"]; H, W = T[0].shape; D = np.load(a[4]) if a[4] else None; T = [np.where(D, -1, t).astype(t.dtype) for t in T] if a[4] else T; (y0, y1), (x0, x1), Z = r(a[0], H), r(a[1], W), int(a[2] or 400); UM = float(a[3] or 7.91); J = json.load(open(M + "/meta.json"))
os.makedirs(O, exist_ok=True); new = not os.path.exists(O + "/sheets.tsv"); f, g = open(O + "/sheets.tsv", "a"), open(O + "/pieces.tsv", "a"); n = int(P)
if new: f.write("sheet\tsegment\trow\tcol\tcm2\n")
cut = lambda a, b: np.linspace(a, b, int(np.ceil((b - a) / Z)) + 1).astype(int)
Y, X = cut(y0, y1), cut(x0, x1)
for i in range(len(Y) - 1):
    for j in range(len(X) - 1):
        q = [t[Y[i]:Y[i + 1] + 1, X[j]:X[j + 1] + 1] for t in T]; m = np.stack(q[::-1], -1).astype(float); ok = (m > 0).all(-1); u = ok[:-1, :-1] & ok[1:, :-1] & ok[:-1, 1:]; A = np.linalg.norm(np.cross(m[1:, :-1] - m[:-1, :-1], m[:-1, 1:] - m[:-1, :-1])[u], axis=-1).sum() * (UM * 1e-4) ** 2
        if A < 1: continue
        k = "s%03d" % n; n += 1; os.makedirs(f"{O}/{k}", exist_ok=True); [tifffile.imwrite(f"{O}/{k}/{c}.tif", t) for c, t in zip("xyz", q)]; json.dump(dict(J, scale=J["scale"]), open(f"{O}/{k}/meta.json", "w")); Image.fromarray(np.where(np.stack(q).min(0) > 0, 90, 0).astype(np.uint8)).save(f"{O}/{k}/filled.png"); s = os.path.basename(M); f.write(f"{k}\t{s}\t{Y[i]}\t{X[j]}\t{A:.2f}\n"); g.write(f"{k}\t{s}\t{Y[i]}\t{X[j]}\n"); print(k, s[:14], "rows %d:%d cols %d:%d" % (Y[i], Y[i + 1], X[j], X[j + 1]), "%.1f cm2" % A)
