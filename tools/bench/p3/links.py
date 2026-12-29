"""links.py OUT.tsv SLAB.x:JOINED...: where uw join left links unmet: |turns off| x weight over the weight, by block of z and by radius (level-2 voxels); the links inside blocks (not the ties between them)"""
import sys, numpy as np, concurrent.futures as C
RB = [0, 300, 600, 1000, 1500, 2000, 2500, 3000, 3500, 6000]
def one(a):
    s, j = a.split(":"); f = open(j, "rb"); h = f.readline().split(); za, nz, nt = int(h[1]), int(h[2]), int(h[3]); ray = np.fromfile(f, "i8", nz * nt + 1); q = int(ray[-1]); r = np.fromfile(f, "f4", q); no = np.fromfile(f, "i4", q)
    g = open(s + ".g", "rb"); n, m, nn = map(int, g.readline().split()[1:]); assert nn == q; E = np.fromfile(g, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); pt = np.fromfile(g, "i4", q); mm = np.fromfile(g, "i1", q)
    c = np.zeros(n, "i4"); c[pt] = no - mm; cnt = np.bincount(pt, minlength=n); R = np.bincount(pt, r, n) / np.maximum(cnt, 1); d = np.abs(c[E["b"]] - c[E["a"]] - E["k"]); w = E["w"].astype("f8"); b = np.digitize((R[E["a"]] + R[E["b"]]) / 2, RB) - 1
    return za, np.bincount(b, w, len(RB) - 1), np.bincount(b, w * d, len(RB) - 1), np.bincount(b, w * (d > 0), len(RB) - 1), np.bincount(d.clip(0, 20), w, 21)
with C.ProcessPoolExecutor(12) as e: L = list(e.map(one, sys.argv[2:]))
W, D, M = (np.array([l[i] for l in L]) for i in (1, 2, 3)); print(f"off by weight {D.sum() / W.sum():.4f}; links unmet, by weight {M.sum() / W.sum():.4f}"); H = sum(l[4] for l in L); print("of the cost, by turns off 1, 2, 3 - 5, 6 +:", *(f"{x / (H * np.arange(21)).sum():.2f}" for x in (H[1], 2 * H[2], (H * np.arange(21))[3:6].sum(), (H * np.arange(21))[6:].sum())))
print("by radius:"); [print(f"  {RB[i]:5d} - {RB[i + 1]:<5d} share of the weight {W[:, i].sum() / W.sum():.3f}  off {D[:, i].sum() / max(W[:, i].sum(), 1e-9):.4f}  share of what is off {D[:, i].sum() / D.sum():.3f}") for i in range(len(RB) - 1)]
print("by block (z of its first slice):"); [print(f"  {l[0]:6d}  off {d.sum() / w.sum():.4f}  share {d.sum() / D.sum():.3f}  worst radius {RB[int(np.argmax(d))]} -") for l, w, d in zip(L, W, D)]
np.savetxt(sys.argv[1], np.c_[[l[0] for l in L], D / np.maximum(W, 1e-9)], fmt="%.4f", delimiter="\t", header="z\t" + "\t".join(f"{RB[i]}-{RB[i + 1]}" for i in range(len(RB) - 1)))
