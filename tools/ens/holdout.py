"""holdout.py LABELS.zarr LEVEL BOXES..: what a label volume says inside held-out boxes goes to "not known", for good: every turn's label there, not only the held-out one's. LEVEL: the volume's voxels are the scan's halved so many times.
BOXES: lines z0 y0 x0 z1 y1 x1 um scan (voxels of the scan's level 0). LABELS: zarr v2, u8, 128^3, zstd, chunks z.y.x; its -c8 beside it is made to fit (the largest value of each 8^3). AFFINE: the volume's place against the scan, if it is not the scan's own grid. Run again it changes nothing; prints what went, and reads the boxes back"""
import collections, gzip, json, os, sys
import numpy as np
from numcodecs import Zstd
Z, LV, F = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; B = 128; J = {}; q = 2 ** LV
rd = lambda p: np.frombuffer(Zstd().decode(open(p, "rb").read()), np.uint8).reshape(B, B, B).copy()
def wr(p, a):
    if not a.any(): os.remove(p); return
    open(p + ".t", "wb").write(Zstd(5).encode(a.tobytes())); os.replace(p + ".t", p)
m = json.load(open(Z + "/.zarray")); assert m["chunks"] == [B] * 3 and m["dtype"] == "|u1" and m["fill_value"] == 0
W = [np.loadtxt(f, dtype=np.int64, usecols=range(6), comments="#", ndmin=2) for f in F]; names = {l.split()[7] for f in F for l in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) if l.strip() and l[0] != "#"}; W = np.concatenate(W)
if "AFFINE" in os.environ:   # (the volume lies on another scan's voxels: a list's 12 numbers, scan voxel -> its voxel; the boxes round the turned boxes)
    M = np.array(os.environ["AFFINE"].split(), float).reshape(3, 4); X = np.stack([np.where([i >> 2 & 1, i >> 1 & 1, i & 1], W[:, 3:], W[:, :3]) @ M[:, :3].T + M[:, 3] for i in range(8)]); W = np.concatenate([np.floor(X.min(0)), np.ceil(X.max(0))], 1).astype(np.int64)
A, E = W[:, :3] // q, -(-W[:, 3:] // q)
assert len(names) == 1, names
for c in os.listdir(Z):   # (only the chunks that are there: the lists hold 800,000 boxes)
    if c[0] == ".": continue
    k = tuple(int(v) for v in c.split(".")); o = np.array(k) * B; h = ((A < o + B) & (E > o)).all(1)
    if h.any(): J[k] = list(zip(np.maximum(A[h], o) - o, np.minimum(E[h], o + B) - o))
gone = ink = n = 0; C8 = Z[:-5] + "-c8.zarr"; T = collections.defaultdict(list)
for k, L in J.items():
    p = f"{Z}/%d.%d.%d" % k
    if not os.path.exists(p): continue
    v = rd(p); old = v.copy()
    for a, b in L: v[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = 0
    d = old != v
    if d.any(): gone += int(((old > 0) & (old != 2) & d).sum()); ink += int(((old > 128) & d).sum()); n += 1; wr(p, v); T[tuple(i // 8 for i in k)].append((k, v.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5))))
for k, L in T.items():
    p = f"{C8}/%d.%d.%d" % k
    if not os.path.exists(p): continue
    v = rd(p)
    for c, s in L: v[tuple(slice(16 * (i % 8), 16 * (i % 8) + 16) for i in c)] = s
    wr(p, v)
bad = 0
for k, L in J.items():
    p = f"{Z}/%d.%d.%d" % k
    if os.path.exists(p): v = rd(p); bad += sum(int(v[a[0]:b[0], a[1]:b[1], a[2]:b[2]].any()) for a, b in L)
print(f"{os.path.basename(Z)}: {sum(map(len, J.values()))} pieces of boxes in {len(J)} chunks that are there; {n} chunks changed, {gone} face voxels ({ink} of them over .5) to not known; boxes that still hold a label: {bad}"); sys.exit(bool(bad))
