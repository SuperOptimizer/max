"""holes.py NODES...: slabs of uw sheets --nodes (or uw join) in the order of z: does one lack surfaces its neighbours have? Rays in 64 sectors and 8 bands of radius; a cell is a hole when it has under a quarter of the crossings (a height) of the
nearer half of ANY neighbour, where that has 2 or more. Prints a slab's share of holes, exits 1 when a slab that is not at an end of the scroll has over 5 %. A slab whose field was cut short by a full disk shows .3 - .4 here; a whole one under .05"""
import sys, numpy as np
A = 64; H = []
for p in sys.argv[1:]:
    f = open(p, "rb"); h = f.readline().split(); nz, nt = int(h[2]), int(h[3]); R = np.fromfile(f, "i8", nz * nt + 1); r = np.fromfile(f, "f4", int(R[-1])); H.append((p, int(h[1]), nz, nt, R, r))
B = np.linspace(0, max(float(np.percentile(h[5][::97], 99.9)) for h in H), 9)
def cells(h, a, b):
    _, _, nz, nt, R, r = h; s, e = R[a * nt], R[b * nt]; ray = np.repeat(np.arange((b - a) * nt), np.diff(R[a * nt:b * nt + 1])); k = np.clip(np.digitize(r[s:e], B) - 1, 0, 7)
    return np.bincount((ray % nt) * A // nt * 8 + k, minlength=A * 8).reshape(A, 8) / ((b - a) * nt / A)
bad = 0; n = len(H); lo = [cells(h, 0, h[2] // 2) for h in H]; hi = [cells(h, h[2] // 2, h[2]) for h in H]
for i in range(n):
    t = m = 0
    for j, mine, its in ((i - 1, lo[i], hi), (i + 1, hi[i], lo)):
        if 0 <= j < n: g = its[j] >= 2; t += g.sum(); m += (g & (mine < its[j] / 4)).sum()
    s = m / max(t, 1); end = i in (0, 1, n - 1); w = s > .05 and not end; bad += w; print(f"{H[i][0]} z {H[i][1]}: holes {s:.3f}{'  LOOK' if w else ''}{'  (an end of the scroll)' if end and s > .05 else ''}")
print(f"holes.py: {bad} of {n} slabs lack surfaces their neighbours have"); sys.exit(int(bad > 0))
