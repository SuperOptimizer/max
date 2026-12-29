"""bysl.py S UM: ground followed slab by slab, cm2: the published strip (old/m, from oldmap.sh) against the one laid anew (lay/s), trusted, most likely and their sum, before geocheck's marks. The new strip's
grades are geo/S/g0.u8 (geomark.sh) or lay/s.g0.u8, as published strips have them; s.g counts "sure" ground as trusted and does not compare (three tables of 29 December 2026 did that)"""
import sys, os, numpy as np
S, um = sys.argv[1], float(sys.argv[2]); D = f"/root/{S}"; cm = (8e-3 * um) ** 2 / 100; sl = np.loadtxt(D + "/slabs.txt", dtype=int); sl = sl[np.argsort(sl[:, 0])]
def table(X, G):
    Z = np.asarray(X[..., 0]) * 2 - .5; o = {}
    for k, z in sl[:, :2]: g = np.asarray(G)[(Z >= z + 64) & (Z < z + 680)]; o[k] = [float((g == v).sum() * cm) for v in (3, 2)]
    return o
h, w = map(int, open(D + "/lay/s.txt").read().split()[:2]); F = next(f for f in (f"/root/geo/{S}/g0.u8", D + "/lay/s.g0.u8") if os.path.exists(f)); T = np.zeros(4)
if F.startswith(D) and os.path.exists(D + "/lay/geo.done"): print("ATTENTION: these grades are the ones after geocheck's marks")
a = table(np.load(D + "/old/m.xyz.npy", mmap_mode="r"), np.load(D + "/old/m.g.npy", mmap_mode="r")); b = table(np.memmap(D + "/lay/s.xyz.f4", "<f4", "r", shape=(h, w, 3)), np.memmap(F, "u1", "r", shape=(h, w))); print("slab, z from: published trusted likely sum | new trusted likely sum | more")
for k, z in sl[:, :2]:
    v = a[k] + b[k]
    if sum(v) > 0: T += v; print(f"{k:4d} {z + 64:6d}: {v[0]:7.1f} {v[1]:7.1f} {v[0] + v[1]:7.1f} | {v[2]:7.1f} {v[3]:7.1f} {v[2] + v[3]:7.1f} | {v[2] + v[3] - v[0] - v[1]:+7.1f}")
print("all: published %.0f + %.0f = %.0f | new %.0f + %.0f = %.0f" % (T[0], T[1], T[0] + T[1], T[2], T[3], T[2] + T[3]))
