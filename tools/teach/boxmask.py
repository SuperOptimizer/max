"""boxmask.py PUB MASKS BOXES.tsv MM UM: adds to segmask.py's masks every node within MM of a held-out box (z0 y0 x0 z1 y1 x1, voxels), in straight distance, through neighbouring windings too. Prints the nodes left before and after."""
import os, sys
import numpy as np, tifffile
P, K, B, MM, UM = sys.argv[1:4] + [float(v) for v in sys.argv[4:6]]; B = np.array([[float(v) for v in l.split()[:6]] for l in open(B) if l.strip() and l[0] != "#"]); r = MM * 1000 / UM
for s in sorted(os.listdir(P)):
    m = np.stack([tifffile.imread(f"{P}/{s}/{c}.tif") for c in "zyx"], -1).astype(np.float32); f = f"{K}/{s}.npy"; k = np.load(f); ok = (m > 0).all(-1); h = np.zeros(ok.shape, bool)
    for b in B: h |= (np.maximum(np.maximum(b[:3] - m, m - b[3:]), 0) ** 2).sum(-1) < r * r
    n = (ok & ~k).sum(); k |= h & ok; np.save(f, k); print(s[:14], n, "->", (ok & ~k).sum())
