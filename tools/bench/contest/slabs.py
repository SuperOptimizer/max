"""slabs.py L4.npy MASKLEVEL ZTOP ZLOW OUT [L4z0]: slabs.txt for the Paris 3 line (tools/bench/p3) on another scroll: slab k at ZTOP + 616 k, k = 0 the topmost, down to ZLOW; each its own box round the scroll (mask over 0, largest bodies), a whole number of tile steps (154) from slab 0's, sides a whole number of 32."""
import sys, numpy as np
from scipy import ndimage as nd
A = np.load(sys.argv[1], mmap_mode="r"); F = 1 << int(sys.argv[2]); ztop, zlow = int(sys.argv[3]), int(sys.argv[4]); NY, NX = int(sys.argv[6]), int(sys.argv[7]); k = 0; R = []; base = None
while ztop + 616 * k > zlow - 616:
    z = ztop + 616 * k; m = np.asarray(A[max(z, 0) // F:min((z + 744) // F + 1, len(A))]).max(0) if z // F < len(A) else None
    lab, n = nd.label(m >= 70); s = nd.sum(m >= 70, lab, range(1, n + 1)); keep = np.isin(lab, 1 + np.nonzero(s >= .02 * s.max())[0]); y, x = np.nonzero(keep); b = [int(v) for v in (y.min() * F - 48, (y.max() + 1) * F + 48, x.min() * F - 48, (x.max() + 1) * F + 48)]
    if base is None: base = (max(b[0], 0) // 2 * 2, max(b[2], 0) // 2 * 2)
    r = []
    for lo, hi, o, top in ((b[0], b[1], base[0], NY), (b[2], b[3], base[1], NX)):
        a = o + (lo - o) // 154 * 154
        while a < 0: a += 154
        r += [a, min(-(-(hi - a) // 32) * 32, (top - a) // 32 * 32)]
    R.append((k, z, *r)); k -= 1
open(sys.argv[5], "w", newline="\n").write("".join(" ".join(map(str, r)) + "\n" for r in R[::-1])); print(open(sys.argv[5]).read()); print("voxels", sum(r[3] * r[5] * 616 for r in R) / 1e9, "G")
