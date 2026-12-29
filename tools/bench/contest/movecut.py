"""movecut.py D K OUT Y X [Y2 X2 at the slab's top]: slab K's digest with the count's cut led behind another centre line: links over the old cut lose their step, links over the new one get it. Prints how well the old slots are found again from the old line"""
import sys, os, numpy as np
D, K, O = sys.argv[1:4]; q = list(map(float, sys.argv[4:])); s = int(open("w/sense").read()); sl = {l.split()[0]: list(map(int, l.split()[1:])) for l in open("slabs.txt")}; z0 = sl[K][0]; U = np.loadtxt("umb0.txt")
f = open(f"{D}/{K}.g", "rb"); n, m = map(int, f.readline().split()[1:]); c = np.fromfile(f, "i4", n); E = np.fromfile(f, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")], m); S = np.fromfile(f"{D}/{K}.s", "i4")[:n]
C = np.load(f"{D}/{K}.geo.npz")["c"].astype("f8"); C = C * (2 if C[:, 1:].max() < 4500 else 1); C[:, 0] += 0 if C[:, 0].min() > 1000 else z0; C = np.vstack([C, np.repeat(C.min(0)[None], max(0, n - len(C)), 0)])[:n]; ok = (C[:, 1:] != C[:, 1:].min(0)).any(1)   # a patch without a place stands at the slab's corner: it gets the mean place of those it is linked to
for r in range(6):
    u = ~ok; i = np.concatenate([E["a"], E["b"]]); j = np.concatenate([E["b"], E["a"]]); t = u[i] & ok[j]; h = np.bincount(i[t], minlength=n); g = h > 0
    if not g.any(): break
    for v in (0, 1, 2): C[g, v] = np.bincount(i[t], C[j[t], v], n)[g] / h[g]
    ok |= g
def slot(y, x): return (np.floor((np.arctan2(C[:, 1] - y, C[:, 2] - x) / 2 / np.pi % 1) * 4096)).astype("i4") % 4096
o = slot(np.interp(C[:, 0], U[:, 0], U[:, 1]), np.interp(C[:, 0], U[:, 0], U[:, 2])); d = (o - S + 2048) % 4096 - 2048; print("patches", n, "with a place", round(ok.mean(), 3), "old slots found again within 40 of 4096:", round((abs(d[ok]) <= 40).mean(), 3), "middle", np.median(d[ok]))
t = np.clip((C[:, 0] - z0) / 744, 0, 1); y = q[0] + (q[2] - q[0]) * t if len(q) > 2 else q[0]; x = q[1] + (q[3] - q[1]) * t if len(q) > 2 else q[1]; N = np.where(ok, slot(y, x), S)
def over(S): be = (S >= 1024) & (S < 3072); up = (S >= 2048).astype("i4"); return np.where(be[E["a"]] & be[E["b"]], up[E["b"]] - up[E["a"]], 0)
a, b = over(S), over(N); print("links over the old cut", int((a != 0).sum()), "over the new", int((b != 0).sum()), "of", m); E["k"] += s * (b - a); os.makedirs(O, exist_ok=True)
with open(f"{O}/{K}.g", "wb") as h: h.write(b"uwv1 %d %d\n" % (n, m)); h.write(c.tobytes()); h.write(E.tobytes())
N.astype("i4").tofile(f"{O}/{K}.s"); r = np.fromfile(f"{D}/{K}.s", "i4")[n:]
if len(r): open(f"{O}/{K}.s", "ab").write(r.tobytes())
