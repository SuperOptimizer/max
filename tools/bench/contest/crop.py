"""crop.py S W: a laid strip S.* cut to its first W columns (a multiple of 8): every layer, x y z and s.txt; what lay beyond is counted first"""
import sys, os, glob, numpy as np
S, W = sys.argv[1], int(sys.argv[2]); L = open(S + ".txt").read().split(); h, w = int(L[0]), int(L[1]); assert W % 8 == 0 and W < w
g = np.memmap(S + ".g.u8", "u1", "r", shape=(h, w)); print("beyond column", W, "pixels by grade", np.bincount(np.asarray(g[:, W:]).ravel(), minlength=4)); del g
for f in sorted(glob.glob(S + ".*.u8") + [S + ".xyz.f4"]):
    n = os.path.getsize(f); c, t = (3, "f4") if f.endswith("xyz.f4") else (1, "u1"); q = next((q for q in (1, 2, 4, 8) if n == -(-h // q) * -(-w // q) * c * np.dtype(t).itemsize), None)
    if q is None: print("LEFT AS IT IS", f, n); continue
    a = np.memmap(f, t, "r", shape=(-(-h // q), -(-w // q), c)); b = f + ".part"; np.asarray(a[:, :W // q]).tofile(b); del a; os.replace(b, f); print(f, q)
open(S + ".txt", "w").write(" ".join([L[0], str(W)] + L[2:]) + "\n")
