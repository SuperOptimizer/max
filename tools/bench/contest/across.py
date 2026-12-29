"""across.py S FILE [HALF 1.2]: columns of the published strip (/root/S/old/m, oldmap.sh) found again on the new one (/root/S/lay/s) by their place in the scan, above and below a crack: does the new count join the two sides at another place? FILE: lines "below above" (cm from the core on the old strip) after a first line "ROWS a0 a1 b0 b1" (the rows of the old strip above and below, cm from the first row).
A column's new place: the middle of where its nodes of followed ground lie on the new strip (nearest node within 3 voxels, HALF mm to each side). Printed in turns: the old and the new distance above less below, over the length of a turn there"""
import sys, os, numpy as np
from scipy.spatial import cKDTree
S, F = sys.argv[1:3]; HALF = float(sys.argv[3]) if len(sys.argv) > 3 else 1.2; um = float(os.environ.get("UM", 9.362)); mm = 8e-3 * um; D = f"/root/{S}/"; T = [l.split() for l in open(F) if l.strip()]; a0, a1, b0, b1 = (int(float(v) * 10 / mm) for v in T[0][1:]); P = [tuple(map(float, l[:2])) for l in T[1:]]
X0, G0 = np.load(D + "old/m.xyz.npy", "r"), np.load(D + "old/m.g.npy", "r"); h, w = map(int, open(D + "lay/s.txt").read().split()[:2]); X1 = np.memmap(D + "lay/s.xyz.f4", "<f4", "r", shape=(h, w, 3)); G1 = np.memmap(D + "lay/s.g.u8", "u1", "r", shape=(h, w)); cm = max(max(p) for p in P); W = min(w, int(cm * 10 / mm * 1.35) + 4000)
def near(ra, rb):   # the new strip's followed nodes whose rows could hold that height, every second one
    x, g = np.asarray(X1[::2, :W:2]).reshape(-1, 3), np.asarray(G1[::2, :W:2]).ravel(); z = np.asarray(X0[ra:rb:8, ::64, 0]); lo, hi = np.nanpercentile(z, [.5, 99.5]); k = (g > 1) & (x[:, 0] > lo - 20) & (x[:, 0] < hi + 20); i = np.nonzero(k)[0]; return cKDTree(x[i]), i
W2 = len(range(0, W, 2)); U = np.loadtxt(D + "umb0.txt"); sides = {"above": near(a0, a1), "below": near(b0, b1)}
def place(side, c, ra, rb):
    t, i = sides[side]; j = int(c * 10 / mm); n = max(int(HALF / mm), 1); x, g = np.asarray(X0[ra:rb, j - n:j + n + 1]), np.asarray(G0[ra:rb, j - n:j + n + 1]); x = x[(g > 1) & np.isfinite(x[..., 0])]
    if len(x) < 200: return np.nan, 0, 0, np.nan
    d, q = t.query(x, distance_upper_bound=1.5, workers=16); k = np.isfinite(d); col = i[q[k]] % W2 * 2 * mm / 10; c_ = np.stack([np.interp(x[:, 0] * 2, U[:, 0], U[:, a]) for a in (1, 2)], 1); r = np.median(np.linalg.norm(x[:, 1:] * 2 - c_, axis=1)); m = np.median(col) if k.any() else np.nan; return m, k.mean(), np.mean(abs(col - m) < .3) if k.any() else 0, 2 * np.pi * r * um / 1e4
print("below above | old turns | new place below (found, together) above (found, together) | new turns")
for b, a in P:
    nb, fb, tb, L = place("below", b, b0, b1); na, fa, ta, L2 = place("above", a, a0, a1); l = np.nanmean([L, L2]); print(f"{b:6.1f} {a:6.1f} | {(a - b) / l:+.2f} | {nb:7.2f} ({fb:.2f}, {tb:.2f}) {na:7.2f} ({fa:.2f}, {ta:.2f}) | {(na - nb) / l:+.2f}   a turn is {l:.2f} cm")
