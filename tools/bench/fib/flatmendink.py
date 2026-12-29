"""flatmendink.py DIR [H W R0 R1 C0 C1]: does the mend help ink (docs/fibre.md, 13)? DIR: ink/{old,mended,wrong-way}.npz (v3, v4, st, mask; 8 pixels a node; p = (v - 1) / 254), mend.f4 [H, W] the shift in voxels. Only nodes R0 .. R1, C0 .. C1 count"""
import sys, numpy as np; from scipy.ndimage import zoom, map_coordinates
D = sys.argv[1]; H, W, R0, R1, C0, C1 = [int(v) for v in sys.argv[2:8]] if len(sys.argv) > 7 else (384, 860, 60, 324, 60, 800); q = np.s_[R0 * 8:R1 * 8, C0 * 8:C1 * 8]; S = ("old", "mended", "wrong-way"); T = ("v3", "v4", "st"); rng = np.random.default_rng(5)
M = {}; ok = True
for s in S: Z = np.load(f"{D}/ink/{s}.npz"); M[s] = {t: (Z[t][q].astype("f4") - 1) / 254 for t in T}; ok = ok & (Z["mask"][q] == 2) & np.all([Z[t][q] > 0 for t in T], 0)
m = np.fromfile(D + "/mend.f4", "<f4").reshape(H, W); y, x = np.mgrid[R0 * 8:R1 * 8, C0 * 8:C1 * 8].astype("f4") / 8; m = abs(map_coordinates(m, [y, x], order=1, mode="nearest")); B = 534; b = (np.arange(m.shape[0]) // B)[:, None] * 100 + np.arange(m.shape[1]) // B; u = np.unique(b); print("pixels that count", ok.mean().round(3), "of", ok.size, "; squares", len(u))
def sums(a, c, k): i = np.searchsorted(u, b[k]); a, c = a[k].astype("f8"), c[k].astype("f8"); f = lambda v: np.bincount(i, v, len(u)); return np.stack([f(np.ones(len(a))), f(a), f(c), f(a * a), f(c * c), f(a * c)])
def r(s): n, a, c, aa, cc, ac = s; return (ac / n - a / n * c / n) / np.sqrt((aa / n - (a / n) ** 2) * (cc / n - (c / n) ** 2))
W_ = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)] )
def both(L):   # the middle over the list of sums: figure, drawn anew
    return np.median([r(s.sum(1)) for s in L]), np.median([r((s @ W_.T)) for s in L], 0)
for n, k in (("over 1 voxel", ok & (m > 1)), (".5 to 1", ok & (m > .5) & (m <= 1)), ("under .5", ok & (m <= .5)), ("all", ok)):
    A = {s: both([sums(M[s][a], M[s][c], k) for a, c in (("v3", "v4"), ("v3", "st"), ("v4", "st"))]) for s in S}; print(f"\nmoved {n}: {k.sum() / ok.sum():.3f} of the ground"); print("  the three with one another:", *[f"{s} {A[s][0]:.3f} +- {A[s][1].std():.3f};" for s in S], *[f"{s} less old {A[s][0] - A['old'][0]:+.4f} +- {(A[s][1] - A['old'][1]).std():.4f};" for s in S[1:]])
    print("  pairs v3-v4, v3-st, v4-st:", *[f"{s} " + " ".join(f"{r(sums(M[s][a], M[s][c], k).sum(1)):.3f}" for a, c in (("v3", "v4"), ("v3", "st"), ("v4", "st"))) + ";" for s in S])
    for s in S[1:]: v = both([sums(M["old"][t], M[s][t], k) for t in T]); print(f"  old with {s}: {v[0]:.3f} +- {v[1].std():.3f}, by net", *[f"{t} {r(sums(M['old'][t], M[s][t], k).sum(1)):.3f}" for t in T])
    print("  over .5, share of the ground:", *[f"{s} " + " ".join(f"{(M[s][t][k] > .5).mean():.3f}" for t in T) + ";" for s in S], "mean p:", *[f"{s} " + " ".join(f"{M[s][t][k].mean():.3f}" for t in T) + ";" for s in S])
