"""gritmask.py OUT HOME K ..: pixels of a laid sheet (surfmap.py) that lie in a block of 32 voxels with .15 and over of its voxels above 170 (HOME/K.grit.npy, gritwatch.py): grit, not papyrus: OUT.grit.u8 (255), and 0 in OUT.ct.u8. Prints the share. Run after `surfmap.py scan`; before it, only the mark is written"""
import sys, os, numpy as np
O, H = sys.argv[1:3]; ks = sorted(map(int, sys.argv[3:])); h, w = map(int, open(O + ".txt").read().split()[:2]); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); ct = np.memmap(O + ".ct.u8", "u1", "r+", shape=(h, w)) if os.path.exists(O + ".ct.u8") else None; M = np.memmap(O + ".grit.u8", "u1", "w+", shape=(h, w)); T = {int(l.split()[0]): [int(v) for v in l.split()[1:]] for l in open("slabs.txt")}; G = {k: np.load(f"{H}/{k}.grit.npy") for k in ks}; n = b = 0
for x0 in range(0, w, 8192):
    x = np.asarray(X[:, x0:x0 + 8192]); ok = np.isfinite(x[..., 0]); v = x[ok] * 2; k = np.clip((v[:, 0] - 11944) // 616, ks[0], ks[-1]).astype(int); m = np.zeros(len(v), bool)
    for q in np.unique(k): i = k == q; g = G[q]; z, y, xx = (np.clip((v[i, a] - o) // 32, 0, s - 1).astype(int) for a, o, s in zip(range(3), (11944 + 616 * q, T[q][1], T[q][3]), g.shape)); r = g[np.minimum(z, 21), y, xx]; m[i] = r > 38
    e = np.zeros(ok.shape, "u1"); e[ok] = m * 255; M[:, x0:x0 + 8192] = e; n += len(m); b += m.sum()
    if ct is not None: c = ct[:, x0:x0 + 8192]; c[e > 0] = 0; ct[:, x0:x0 + 8192] = c
print(f"{O}: grit on {b / max(n, 1):.4f} of {n * (18.724e-4 * float(open(O + '.txt').read().split()[4])) ** 2:.0f} cm2")
