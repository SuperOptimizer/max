"""judge.py SHT TILEDIR [OZ OY OX]: the sheets of stk sheets, judged on their own lines (no export wanted) by plain tiles of a grid the solve has not seen: of pairs of points of one sheet 40, 100 and 160 voxels apart, both on a band over .5 in one window, the share it calls different layers (a phase step over half a turn), with its jackknife error over blocks of 192 x 192 voxels in y and x. O..: added to the tiles' places. The same net reads both grids: what it always gets wrong does not show"""
import sys, os, glob, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from tops import read
sht, d = sys.argv[1:3]; O = np.array(list(map(int, sys.argv[3:6])) or [0, 0, 0]); H = 96; c = 16 * (float(os.environ.get("UM", 8.139)) * 1e-4) ** 2; T = np.array([list(map(int, l.split())) for f in glob.glob(d + "/tiles*.tsv") for l in open(f) if l[0] != "#"]); T = T[[os.path.exists(f"{d}/t{t[0]:07d}.bin") for t in T]]; z0, nz, nx, S = read(sht); A = np.sort([len(s[1]) * c for s in S])[::-1]; R = []
za, zb = T[:, 4].min() + O[0], T[:, 4].max() + O[0] + 192
def err(P, e): _, k = np.unique((P[:, 0] // 192).astype(int) * 10 ** 6 + (P[:, 1] // 192).astype(int) * 1000 + (P[:, 2] // 192).astype(int), return_inverse=True); s, m = np.bincount(k, e), np.bincount(k); j = (s.sum() - s) / np.maximum(m.sum() - m, 1); return "%.2f +- %.2f" % (100 * e.mean(), 100 * np.sqrt((len(m) - 1) * j.var()))
for D in (10, 25, 40):
    P, Q = [], []
    for s in S:
        w = (z0 + 4 * s[1] >= za) & (z0 + 4 * s[1] < zb)
        if w.sum() < 50: continue
        i0, j0 = s[1][w].min(), s[2][w].min(); Y = np.full((s[1][w].max() - i0 + 1, s[2][w].max() - j0 + 1), np.nan, "f4"); Y[s[1][w] - i0, s[2][w] - j0] = s[3][w]
        for a, b, e, h in (((slice(None, -D), slice(None)), (slice(D, None), slice(None)), D, 0), ((slice(None), slice(None, -D)), (slice(None), slice(D, None)), 0, D)):
            i, j = np.nonzero(np.isfinite(Y[a]) & np.isfinite(Y[b])); g = (i + j) % 3 == 0; i, j = i[g], j[g]; P.append(np.c_[z0 + 4 * (i + i0) + .5, Y[i, j], 4 * (j + j0) + .5]); Q.append(np.c_[z0 + 4 * (i + e + i0) + .5, Y[i + e, j + h], 4 * (j + h + j0) + .5])
    P, Q = np.concatenate(P), np.concatenate(Q); o = np.argsort(P[:, 2]); R.append((D, P[o], Q[o], np.zeros(len(P), int), np.zeros(len(P), int)))
for t in T:
    o = t[4:7] + O; b = np.fromfile(f"{d}/t{t[0]:07d}.bin", "u1"); ph = b[:2 * H ** 3].view("i2").reshape(H, H, H) / 2048.; bd = b[2 * H ** 3:3 * H ** 3].reshape(H, H, H)
    for D, P, Q, n, bad in R:
        u, w = np.searchsorted(P[:, 2], (o[2] + 8, o[2] + 184)); k = np.flatnonzero(((P[u:w] >= o + 8) & (P[u:w] < o + 184) & (Q[u:w] >= o + 8) & (Q[u:w] < o + 184)).all(1)) + u
        if len(k): i, j = (tuple(np.clip(np.rint((x[k] - o) / 2 - .25).astype(int), 0, H - 1).T) for x in (P, Q)); ok = (bd[i] > 127) & (bd[j] > 127); n[k] += ok; bad[k] += ok & (np.abs(ph[i] - ph[j]) > .5)
print(f"{len(S)} sheets, {A.sum():.1f} cm2 seen along y, half of it in sheets over {A[np.searchsorted(np.cumsum(A), A.sum() / 2)]:.2f}; judged by {len(T)} windows of z {za} .. {zb}: " + "; ".join(f"{4 * D} voxels: {(n > 0).sum()} pairs, apart {err(P[n > 0], bad[n > 0] / n[n > 0])} %" for D, P, Q, n, bad in R))
