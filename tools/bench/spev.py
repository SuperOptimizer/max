"""spev.py OUT.npz Z0 Z1 [K 384]: evidence for spfit.py from the three whole passes of PHerc0332: K points a tile on papyrus with a trusted phase (scan voxels z y x), the tile's own count there (its sign from our sync); docs/wsm.md, "One smooth map for all sheets" """
import sys, glob, numpy as np
from concurrent.futures import ThreadPoolExecutor
OUT, Z0, Z1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); K = int(sys.argv[4]) if len(sys.argv) > 4 else 384;
def rows(g): return {int(w[0]): [int(v) for v in w[1:7]] for f in glob.glob(g) for w in map(str.split, open(f)) if w[0][0] != "#"}
def signs(f): return {int(w[0]): int(w[1]) for w in map(str.split, open(f)) if w[0][0] != "#"}
def pick(ph, bd, m, h, org, seed):
    e = max(3, h // 12); M = np.zeros((h,) * 3, bool); M[e:-e, e:-e, e:-e] = True; q = np.flatnonzero(M & (m > 0) & (bd > 64))
    if len(q) < 2000: return None
    q = np.random.default_rng(seed).choice(q, K, replace=False); return np.stack(np.unravel_index(q, (h,) * 3), 1) * 2. + 1 + org, ph.ravel()[q] / 2048.
def one(a):
    k, i, w, sg = a
    h = 64 if k == 0 else 96; e = h ** 3; b = np.fromfile(f"{DIR[k]}/t{i:07d}.bin", np.uint8); ph, bd, m = b[:2 * e].view("i2").reshape(h, h, h), b[2 * e:3 * e].reshape(h, h, h), b[3 * e:].reshape(h, h, h)
    s = pick(ph.astype("f4"), bd, m, h, np.array(w[3:]), i); return None if s is None else (k, i, s[0], sg * s[1] * (-1 if k == 2 else 1))   # (the shifted pass: its sync came out the other way round as a whole)
DIR = ["data/m15/t", "data/sp/tA", "data/sp/tB"]; J = []   # (tA, tB: uw unkeep of the kept passes, rows 18 - 36)
for k, g, s in ((0, "data/m15/t/tiles*.tsv", "data/m15/w.tsv"), (1, DIR[1] + "/tiles*.tsv", "data/full/sync.i16.tsv"), (2, DIR[2] + "/tiles*.tsv", "data/shiftB/w.tsv")):
    R, S = rows(g), signs(s); side = 128 if k == 0 else 192; n = len(J); J += [(k, i, w, S[i]) for i, w in R.items() if i in S and w[3] + side > Z0 and w[3] < Z1]; print("pass", k, len(R), "tiles, in the slab", len(J) - n, flush=True)
with ThreadPoolExecutor(6) as ex: L = [r for r in ex.map(one, J) if r]
np.savez(OUT, k=np.array([r[0] for r in L], "i1"), idx=np.array([r[1] for r in L]), p=np.stack([r[2] for r in L]).astype("f4"), w=np.stack([r[3] for r in L]).astype("f4")); print(len(L), "tiles written")
# the CT's own normals (w0332: a value each 8 x 4 x 4 voxels), where they are plain: 3 million drawn
rng = np.random.default_rng(9); X, N = [], []
for q in range(Z0 // 256 * 256, Z1, 256):
    f = open(f"data/w0332/n{q}.uwn", "rb"); h = f.readline().split(); V = np.memmap(f"data/w0332/n{q}.uwn", np.uint8, "r", f.tell(), (int(h[2]), 4, int(h[4]), int(h[5]))); n = 4000000
    for i in range(V.shape[0]):
        A = np.array(V[i]); j = rng.integers(0, A[0].size, n // V.shape[0]); v = A.reshape(4, -1)[:, j]; g = (v[0] > 0) & (v[2] > 127); a, b = ((v[c][g].astype("f4") - 1) / 127 - 1 for c in (0, 1)); nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2], 1); nv /= np.linalg.norm(nv, axis=1, keepdims=True); y, x = np.divmod(j[g], A.shape[2]); X.append(np.stack([np.full(len(y), q + 8 * i + 4.), y * 4 + 2., x * 4 + 2.], 1).astype("f4")); N.append(nv.astype("f4"))
X, N = np.concatenate(X), np.concatenate(N); m = (X[:, 0] > Z0) & (X[:, 0] < Z1); X, N = X[m], N[m]; Q = dict(np.load(OUT)); np.savez(OUT, **Q, np=X, nv=N); print(len(X), "normals")
