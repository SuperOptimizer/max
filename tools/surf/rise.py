"""rise.py: going outwards through a laid strip, the next sheet must have a higher wrap number. rise(DIR, ref, files) -> for each file of wrap numbers (turns' OUT.i16) the share of steps to the next sheet with no rise, in per cent: all, and by the sheet's place from the middle.
Sections every STEP voxels of height (from each column the point nearest to it), 360 rays from the line ref (z y x in voxels), sheets under 60 voxels apart"""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
K = 360; X = Ts = Z = None
def cols(a):
    p = np.array(X[:, a:a + 1024]) * 2 - .5; z = np.where(p[..., 0] == p[..., 0], p[..., 0], 1e9); n = z.shape[1]; O = np.full((len(Z), n, 2 + len(Ts)), np.nan, "f4"); t = [np.asarray(q[:, a:a + 1024]) for q in Ts]; j = np.arange(n)
    for k, u in enumerate(Z):
        d = np.abs(z - u); i = d.argmin(0); g = d[i, j] < 9; O[k, g, 0], O[k, g, 1] = p[i[g], j[g], 1], p[i[g], j[g], 2]
        for e, q in enumerate(t): O[k, g, 2 + e] = q[i[g], j[g]]
    return O
def rise(D, c, files, STEP=800):
    global X, Ts, Z
    X = np.load(D + "/u.xyz.npy", mmap_mode="r"); h, w = X.shape[:2]; Ts = [np.memmap(f, "<i2", "r", shape=(h, w)) for f in files]; Z = np.arange(600., float(np.nanmax(X[::50, ::50, 0])) * 2, STEP)
    with ProcessPoolExecutor(int(os.environ.get("NP", "8"))) as ex: S = np.concatenate(list(ex.map(cols, range(0, w, 1024))), 1)
    O = []
    for k, z in enumerate(Z):
        s = S[k]; ok = s[:, 0] == s[:, 0]
        if ok.sum() < 1000: continue
        y, x = s[:, 0] - np.interp(z, c[:, 0], c[:, 1]), s[:, 1] - np.interp(z, c[:, 0], c[:, 2]); t = np.arctan2(y, x) / (2 * np.pi) * K; r = np.hypot(y, x); d = np.diff(t); d -= K * np.round(d / K); t0 = t[:-1]; m = ok[:-1] & ok[1:] & (np.hypot(np.diff(y), np.diff(x)) < 16) & (np.abs(d) < 40)
        lo, hi = np.minimum(t0, t0 + d), np.maximum(t0, t0 + d); n = np.where(m, np.floor(hi - .5) - np.floor(lo - .5), 0).astype(int); i = np.repeat(np.arange(len(n)), n); o = np.arange(len(i)) - np.repeat(np.cumsum(n) - n, n); q = np.floor(lo[i] - .5) + 1 + o + .5; f = (q - t0[i]) / d[i]; R = r[i] + f * (r[i + 1] - r[i]); b = (np.floor(q) % K).astype(int); T = s[i, 2:]; same = (s[i, 2:] == s[i + 1, 2:]).all(1)
        o = np.lexsort((R, b)); R, b, T, same = R[o], b[o], T[o], same[o]; pos = np.arange(len(b)) - np.searchsorted(b, b); e = np.flatnonzero((np.diff(b) == 0) & (np.diff(R) < 60) & (np.diff(R) > 3) & same[1:] & same[:-1]); O.append(np.column_stack([pos[e], T[e + 1] - T[e]]))
    O = np.concatenate(O); N = O[:, 0]
    P = ((0, 3), (3, 6), (6, 10), (10, 20), (20, 40), (40, 999)); return [dict(all=round(100 * float((O[:, 1 + j] < 1).mean()), 3), by=[round(100 * float((O[(N >= a) & (N < b), 1 + j] < 1).mean()), 2) if ((N >= a) & (N < b)).any() else None for a, b in P]) for j in range(len(files))]
if __name__ == "__main__":
    for f, r in zip(sys.argv[3:], rise(sys.argv[1], np.loadtxt(sys.argv[2]), sys.argv[3:])): print(f, r)
