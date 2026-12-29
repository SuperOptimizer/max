"""ends.py LINES.npz NET.p z0,y0,x0 NZ,NY,NX: why traced H lines end, by the net's own output (V, H first; the box's corner at z0,y0,x0): is there another line on straight ahead, does the signal go on, come back, or stay away. Ends within .5 mm of the box's faces are left out"""
import sys, numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
F = np.load(sys.argv[1]); O = np.array([float(v) for v in sys.argv[3].split(",")]); N = tuple(int(v) for v in sys.argv[4].split(",")); A = np.memmap(sys.argv[2], "u1", "r", shape=(7, *N)); P, off, fam = F["pts"], F["off"], F["fam"]; L = [P[a:b].astype("f8") - O for a, b, f in zip(off, off[1:], fam) if f == "H"]; H = np.asarray(A[1]); V = np.asarray(A[0])
E, T, ln = [], [], []
for k, p in enumerate(L):
    for a, b in ((p[0], p[min(8, len(p) - 1)]), (p[-1], p[-min(9, len(p))])):
        if (a > 53).all() and (a < np.array(N) - 53).all(): E.append(a); T.append((a - b) / np.linalg.norm(a - b)); ln.append(k)
E, T, ln = np.array(E), np.array(T), np.array(ln); own = np.repeat(np.arange(len(L)), [len(p) for p in L]); tr = cKDTree(np.concatenate(L)); s = np.arange(6, 215, 4.)
u = np.cross(T, [1, 0, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(T, u)
def ahead(M, s, r):   # the strongest signal at distance s ahead, within r times s to the sides (at least 3 voxels)
    o = np.zeros(len(E), "f4"); q = max(3, r * s)
    for a in np.linspace(-q, q, 5):
        for b in np.linspace(-q, q, 5): o = np.maximum(o, map_coordinates(M, (E + s * T + a * u + b * w).T, order=1, mode="constant"))
    return o
S = np.stack([ahead(H, d, .1) for d in s], 1); X = np.stack([ahead(V, d, .1) for d in s], 1); line = np.zeros((len(E), len(s)), bool)
for i, d in enumerate(s):
    for k, c in enumerate(tr.query_ball_point(E + d * T, max(4, .1 * d))): line[k, i] = any(own[j] != ln[k] for j in c)
um = 9.4; first = lambda M: np.where(M.any(1), s[M.argmax(1)] * um, np.inf); a, b = first(line), first(S >= 76.5); c = first((S < 76.5) & (X < 76.5))
print(len(E), "H ends inside; another line straight ahead within .15 mm", np.mean(a <= 150).round(3), "within .6", np.mean(a <= 600).round(3), "within 2 mm", np.mean(a <= 2000).round(3)); print("the H signal goes on at once (.06 mm ahead)", np.mean(b <= 60).round(3), "; comes back within .15 mm", np.mean((b > 60) & (b <= 150)).round(3), ".15 to .6", np.mean((b > 150) & (b <= 600)).round(3), ".6 to 2", np.mean((b > 600) & (b <= 2000)).round(3), "not within 2 mm", np.mean(b > 2000).round(3)); g = b > 60; print("where it does not go on: V signal there instead", np.mean((X[g][:, 0] >= 76.5)).round(3))
