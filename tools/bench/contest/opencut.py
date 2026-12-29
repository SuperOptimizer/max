"""opencut.py cut K D OUT S | read K D OUT S [FAR 2100]: the winding sense read off directly. cut: slab K's digest without the links over the cut (OUT/K.g), to be solved as an open band. read: after that solve, by how much the count really changes over the cut (from the left-out links; it must be the sense, +1 or -1), by weight, in 22 blocks of height, on all ground and farther than FAR voxels from the line. S: the sense that stands in D's links"""
import sys, os, numpy as np
W, K, D, O, s = *sys.argv[1:5], int(sys.argv[5]); FAR = float(sys.argv[6]) if len(sys.argv) > 6 else 2100
f = open(f"{D}/{K}.g", "rb"); n, m = map(int, f.readline().split()[1:]); c = np.fromfile(f, "i4", n); E = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); S = np.fromfile(f"{D}/{K}.s", "i4")[:n]
be = (S >= 1024) & (S < 3072); up = (S >= 2048).astype("i4"); a, b = E["a"], E["b"]; x = np.where(be[a] & be[b], up[b] - up[a], 0)
if W == "cut":
    os.makedirs(O, exist_ok=True); k = E[x == 0]
    with open(f"{O}/{K}.g", "wb") as h: h.write(b"uwv1 %d %d\n" % (n, len(k))); h.write(c.tobytes()); h.write(k.tobytes())
    print(K, "links left out", int((x != 0).sum()), "of", m); sys.exit()
U = np.loadtxt("umb0.txt"); z0 = {l.split()[0]: int(l.split()[1]) for l in open("slabs.txt")}[K]; N = np.fromfile(f"{O}/{K}.n", "i4")[:n]; C = np.load(f"{D}/{K}.geo.npz")["c"].astype("f8"); C = C * (2 if C[:, 1:].max() < 4500 else 1); C[:, 0] += 0 if C[:, 0].min() > 1000 else z0
q = np.flatnonzero(x); a = E["a"][q]; g = a < len(C); g &= abs(C[np.minimum(a, len(C) - 1)]).sum(1) > 0; q = q[g]; a = E["a"][q]; b = E["b"][q]; w = E["w"][q].astype("f8"); o = (N[b] - N[a] - E["k"][q]) * x[q] + s; p = C[a]
r = np.hypot(p[:, 1] - np.interp(p[:, 0], U[:, 0], U[:, 1]), p[:, 2] - np.interp(p[:, 0], U[:, 0], U[:, 2])); h = np.clip((p[:, 0] - p[:, 0].min()) // 32, 0, 21).astype(int)
for nm, t in (("all", r > -1), ("far", r > FAR)):
    P, M, T = [np.bincount(h[t & u], w[t & u], 22) for u in (o == 1, o == -1, o < 99)]; d = P - M; v, i = np.unique(o[t], return_inverse=True); V = np.bincount(i, w[t]) if len(v) else np.zeros(0); j = np.argsort(-V)[:7]
    print(f"{nm} slab {K}: weight over the cut {T.sum():.0f}, +1 {P.sum() / max(T.sum(), 1):.3f}, -1 {M.sum() / max(T.sum(), 1):.3f}; +1 less -1 a block {d.mean():.0f} +- {d.std() / 22 ** .5:.0f}; changes", dict(zip(v[j].tolist(), (V[j] / max(V.sum(), 1)).round(3).tolist())))
