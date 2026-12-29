"""prepr.py SCROLL L4LOW.npy L4HIGH-RESERVED.npy Z0HIGH KHI --reserved-read: slabs 0 .. KHI above a scroll's lower part (slab 0's place and lattice are the lower part's), mask and centre line up to the scan's end, as slabs.py and prep.py make them, with the settings of the lower part: pkg/SCROLL-RESERVED-slabs.txt, -mask.bin, -umb.txt. For unwrapping and reading only (docs/wsm.md, "Above the bar")"""
import sys, json, urllib.request, numpy as np
from scipy import ndimage as nd
assert "--reserved-read" in sys.argv, "slices above the bar are not read without --reserved-read"
S = sys.argv[1]; C = json.load(open(f"pkg/{S}.json")); lo, hi = np.load(sys.argv[2], mmap_mode="r"), np.load(sys.argv[3], mmap_mode="r"); z0, KHI = int(sys.argv[4]), int(sys.argv[5]); b0, NZ, NY, NX = C["base"], *C["shape"]
A = np.zeros((-(-NZ // 16), *lo.shape[1:]), "u1"); A[:z0 // 16] = lo[:z0 // 16]; n = min(len(hi), len(A) - z0 // 16); A[z0 // 16:z0 // 16 + n] = hi[:n]; W = None if "--own" in sys.argv else C.get("old")
if W: g = np.rint(np.arange(len(A)) - (W["shift"][0] + (np.arange(len(A)) * 16 - W["at"]) * W["stretch"]) / 16).astype(int); A = np.where(((g >= 0) & (g < len(A)))[:, None, None], A[np.clip(g, 0, len(A) - 1)], 0).astype("u1")   # an older volume's coarse scan, moved to the one that is read (lo and hi as they come, not moved before); --own: they are of the volume that is read
R = [l for l in open(f"pkg/{S}-slabs.txt").read().splitlines() if l.split()[0] == "0"]
for k in range(1, KHI + 1):
    z = b0[0] + 616 * k; assert z + 710 <= NZ; m = A[z // 16:(z + 744) // 16 + 1].max(0); lab, c = nd.label(m >= 70); s = nd.sum(m >= 70, lab, range(1, c + 1)); y, x = np.nonzero(np.isin(lab, 1 + np.nonzero(s >= .02 * s.max())[0])); r = []
    for l, h, o, top in ((y.min() * 16 - 48, (y.max() + 1) * 16 + 48, b0[1], NY), (x.min() * 16 - 48, (x.max() + 1) * 16 + 48, b0[2], NX)):
        a = o + (int(l) - o) // 154 * 154
        while a < 0: a += 154
        r += [a, min(-(-(int(h) - a) // 32) * 32, (top - a) // 32 * 32)]
    R.append(" ".join(map(str, (k, z, *r))))
open(f"pkg/{S}-RESERVED-slabs.txt", "w", newline="\n").write("\n".join(R) + "\n"); print("\n".join(R))
J = json.load(urllib.request.urlopen(C["umb"], timeout=60)); P = np.array(sorted((p["z"], p["y"], p["x"]) for p in J["control_points"]), "f8"); W = C.get("old"); P = P + np.array(W["shift"]) + np.outer((P[:, 0] - W["at"]) * W["stretch"], [1, 0, 0]) if W else P; z = np.arange(0, NZ + 100, 100)
low = np.loadtxt(f"pkg/{S}-umb.txt"); U = np.stack([z, np.interp(z, P[:, 0], P[:, 1]), np.interp(z, P[:, 0], P[:, 2])], 1); f = open(f"pkg/{S}-RESERVED-umb.txt", "w", newline="\n"); np.savetxt(f, U, "%.1f"); f.close(); q = low[:, 0] <= 9200; print("centre line: off the lower part's below 9,200 by at most", abs(U[:len(low)][q] - low[q]).max())
m = (A >= C["mask"]).astype("u1"); open(f"pkg/{S}-RESERVED-mask.bin", "wb").write(b"mask 16 %d %d %d\n" % m.shape + m.tobytes()); print("mask", m.shape, "papyrus above the bar", round(float(m[-(-C["bar"] // 16):].sum() / m.sum()), 3), "of the scroll")
