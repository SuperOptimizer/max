"""unmet.py K J ..: unmet weight of solves of one slab, whole and by distance from J's first line (umb0.txt), 300 voxels a step"""
import sys, numpy as np
K = sys.argv[1]; U = np.loadtxt("umb0.txt"); z0 = {l.split()[0]: int(l.split()[1]) for l in open("slabs.txt")}[K]; G = None
for D in sys.argv[2:]:
    try:
        f = open(f"{D}/{K}.g", "rb"); n, m = map(int, f.readline().split()[1:]); np.fromfile(f, "i4", n); E = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); c = np.fromfile(f"{D}/{K}.n", "i4")[:n]
    except OSError: print(D, "not there"); continue
    w = E["w"].astype("f8"); un = (c[E["b"]] - c[E["a"]] != E["k"]) * w
    if G is None: C = np.load(f"{D}/{K}.geo.npz")["c"].astype("f8"); C = C * (2 if C[:, 1:].max() < 4500 else 1); C[:, 0] += 0 if C[:, 0].min() > 1000 else z0; G = C
    a = np.minimum(E["a"], len(G) - 1); r = np.minimum(np.hypot(G[a, 1] - np.interp(G[a, 0], U[:, 0], U[:, 1]), G[a, 2] - np.interp(G[a, 0], U[:, 0], U[:, 2])) // 300, 9).astype(int)
    print(f"{D:<10} unmet {un.sum():9.0f} of {w.sum():.0f} = {un.sum() / w.sum():.4f}  by distance", (np.bincount(r, un, 10) / np.maximum(np.bincount(r, w, 10), 1)).round(3).tolist())
