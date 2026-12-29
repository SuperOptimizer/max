"""boxcut.py LABELS.zarr BOXES.tsv MM UM: sets to unknown, in place, all labels within MM of the hold-out boxes (z0 y0 x0 z1 y1 x1, half-open, voxels of the labels' level) and mends the companion LABELS-c8.zarr. Prints what went."""
import glob, os, sys
import numpy as np
from numcodecs import Zstd
D, F, MM, UM = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); Z = Zstd(5); R = MM * 1000 / UM; C = D[:-5] + "-c8.zarr"; n = np.zeros(2, int); B = [list(map(int, l.split()[:6])) for l in open(F) if l.strip() and l[0] != "#"]
rd = lambda p: np.frombuffer(Z.decode(open(p, "rb").read()), np.uint8).reshape(128, 128, 128).copy()
def wr(p, a): open(p, "wb").write(Z.encode(a.tobytes())) if a.any() else os.remove(p)
for p in glob.glob(D + "/*.*.*"):
    k = np.array([int(v) for v in os.path.basename(p).split(".")]); o = k * 128; near = np.zeros((128,) * 3, bool)
    for b in B:
        lo, hi = np.array(b[:3]), np.array(b[3:]) - 1
        if (np.maximum(np.maximum(lo - o - 127, o - hi), 0) ** 2).sum() > R * R: continue
        d = [np.maximum(np.maximum(lo[i] - (o[i] + np.arange(128)), o[i] + np.arange(128) - hi[i]), 0.) ** 2 for i in range(3)]; near |= d[0][:, None, None] + d[1][None, :, None] + d[2][None, None] <= R * R
    if not near.any(): continue
    a = rd(p); h = near & (a > 0)
    if not h.any(): continue
    n += ((a[h] == 255).sum(), (a[h] == 1).sum()); a[near] = 0; wr(p, a)
    q = C + "/" + ".".join(map(str, k // 8)); c = rd(q); s = tuple(slice(int(v) * 16, int(v) * 16 + 16) for v in k % 8); c[s] = a.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)); wr(q, c)
print("%s: within %.1f mm of %d boxes: ink %d, blank %d voxels taken out" % (os.path.basename(D), MM, len(B), *n))
