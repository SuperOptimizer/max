"""centres.py AXES.tsv OUT.txt [LEAST .70]: the centre lines of axes96.py as `cube --centre` reads them. A scan whose planes fit under LEAST in the mean has no line (a flat piece has no middle that its sheets go round);
else planes under LEAST - .05 are left out, and each place is the middle one of itself and its two neighbours"""
import sys, numpy as np
A = {}; least = float(sys.argv[3]) if len(sys.argv) > 3 else .70
for l in open(sys.argv[1]): s, um, z, y, x, f = l.split("\t"); A.setdefault((s, um), {})[float(z)] = (float(y), float(x), float(f))
n = 0
with open(sys.argv[2], "w") as o:
    o.write("# scan, um a voxel of level 0, z y x of the scroll's middle in voxels of level 0\n")
    for (s, um), d in sorted(A.items()):
        q = np.array([(z, *v) for z, v in sorted(d.items())]); g = q[q[:, 3] >= least - .05]
        if q[:, 3].mean() < least or len(g) < 2: print(f"{s.split('/')[0]:14s} {len(q):3d} planes, fit {q[:, 3].mean():.2f}: no line"); continue
        p = g[:, 1:3].copy()
        for i in range(1, len(g) - 1): p[i] = np.median(g[i - 1:i + 2, 1:3], 0)
        for i in range(len(g)): o.write(f"{s} {um} {g[i, 0]:.0f} {p[i, 0]:.0f} {p[i, 1]:.0f}\n")
        n += 1; print(f"{s.split('/')[0]:14s} {len(q):3d} planes, fit {q[:, 3].mean():.2f}, {len(g)} used; a step from plane to plane {np.median(np.hypot(*np.diff(p, axis=0).T)) * float(um) / 1000:.1f} mm")
print(n, "scans with a line of", len(A))
