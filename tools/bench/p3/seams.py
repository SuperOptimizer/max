"""seams.py JOINED...: where two joined blocks lie over each other, the share of the crossings both have (one ray, radii within .05) that carry one number"""
import sys, numpy as np
def load(p):
    f = open(p, "rb"); h = f.readline().split(); z, nz, nt = map(int, h[1:4]); R = np.fromfile(f, "i8", nz * nt + 1); m = int(R[-1]); return z // 8, nz, nt, R, np.fromfile(f, "f4", m), np.fromfile(f, "i4", m)
a = load(sys.argv[1]); o = []
for p in sys.argv[2:]:
    b = load(p); z0, z1, nt = b[0], min(a[0] + a[1], b[0] + b[1]), a[2]; K = []
    for q in (a, b):
        i, j = (z0 - q[0]) * nt, (z1 - q[0]) * nt; ray = np.repeat(np.arange(j - i), np.diff(q[3][i:j + 1])); s = slice(q[3][i], q[3][j]); K.append((ray * 100000 + np.rint(q[4][s] * 10).astype("i8"), q[5][s]))
    _, i, j = np.intersect1d(K[0][0], K[1][0], return_indices=True); o.append((K[0][1][i] == K[1][1][j]).mean()); a = b
o = np.array(o); print("seams, one number:", np.round(100 * o, 1), "min %.1f median %.1f max %.1f" % (100 * o.min(), 100 * np.median(o), 100 * o.max()))
