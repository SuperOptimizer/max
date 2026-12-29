"""slope.py FLD OUT.fld [SIGMA 2]: a field of stk solve with other slopes for stk sheets to follow: not the scan's own directions but those of the layer numbers themselves, smoothed over SIGMA cells of 8 voxels, whole steps left out.
On PHerc0608p most of the scan's directions are the grain of the papyrus, not the way of the sheets (median slope along x .6 for .08 of the numbers): with them 23 % of the crossings came into sheets, with these 93 %, and the windows of a grid the solve had not seen called fewer pairs of one sheet two layers (docs/unroll.md)"""
import sys, numpy as np; from scipy import ndimage as I
f = open(sys.argv[1], "rb"); h = f.readline(); sh = tuple(map(int, h.split()[4:7])); n = sh[0] * sh[1] * sh[2]; s = float(sys.argv[3]) if len(sys.argv) > 3 else 2.
S, W, TZ, TX, PL = (np.fromfile(f, t, n).reshape(sh) for t in ("f4", "u1", "i2", "i2", "u1")); rest = f.read(); u = W > 0; D = []
for a in range(3):   # the step to the next cell, where both are known and no layer lies between
    p, k = [slice(None)] * 3, [slice(None)] * 3; p[a], k[a] = slice(1, None), slice(None, -1); p, k = tuple(p), tuple(k); e = np.diff(S, axis=a); m = u[p] & u[k] & (np.abs(e) < (1.5 if a == 1 else .45)); E = np.zeros(sh, "f4"); E[k] = np.where(m, e, 0); M = np.zeros(sh, "f4"); M[k] = m; del e, m
    I.gaussian_filter(E, s, output=E); I.gaussian_filter(M, s, output=M); M += 1e-3; E /= M; D.append(E); del M
np.maximum(D[1], .1, out=D[1])
with open(sys.argv[2], "wb") as o:
    o.write(h); S.tofile(o); W.tofile(o)
    for d in (D[0], D[2]): d /= D[1]; d *= 4096; np.clip(np.rint(d), -32000, 32000).astype("i2").tofile(o)
    PL.tofile(o); o.write(rest)
q = np.random.default_rng(0).choice(np.flatnonzero(u.ravel()), 200000); print("slopes, median |z| |x|: the scan's %.3f %.3f, the numbers' %.3f %.3f" % tuple(np.median(np.abs(v.ravel()[q])) / 4096 for v in (TZ, TX, D[0], D[2])))
