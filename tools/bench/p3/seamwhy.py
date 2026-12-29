"""seamwhy.py PREFIX STRIP.npz UMB.txt CT.u8: the lost places of a long strip (longstrip.py): what the field holds there (nothing; the count off by about a whole number; a slope between), how dark the scan is, and whether they lie nearer than chance to the solver's edges: sectors of angle (32, both halves), its chunks (256 voxels), its blocks (32), the tiles' borders of the four grids"""
import sys, numpy as np
PF, ST, UM, CT = sys.argv[1:5]; S, O = (640, 6208, 9152), np.array((11944., 2688, 704)); h = tuple(v // 2 for v in S); num, phi, ct = np.memmap(PF + ".num.i16", "i2", "r", shape=h), np.memmap(PF + ".phi.i8", "i1", "r", shape=h), np.memmap(CT, "u1", "r", shape=S); Z = np.load(ST); P, K = Z["points"].astype("f8"), Z["found"]; U = np.loadtxt(UM); q = P - O; i = tuple(np.clip(np.floor(q[..., c] / 2).astype(int), 0, h[c] - 1) for c in range(3)); n = num[i]; F = np.where(n > -32768, n + phi[i] / 254., np.nan)
cy, cx = (np.interp(P[..., 0], U[:, 0], U[:, c]) for c in (1, 2)); a = np.arctan2(P[..., 1] - cy, P[..., 2] - cx) / (2 * np.pi) % 1; r = np.hypot(P[..., 1] - cy, P[..., 2] - cx)
L = np.full(K.shape, np.nan)   # the number wanted: the last found one's, carried along the row (it steps at the cut)
for k in range(K.shape[1]):
    g = np.where(K[:, k], np.round(F[:, k]), np.nan); j = np.maximum.accumulate(np.where(np.isfinite(g), np.arange(len(g)), 0)); L[:, k] = g[j]
d = F - L; m = ~K; no = np.isnan(F); I = ct[tuple(np.clip(np.floor(q[..., c]).astype(int), 0, S[c] - 1) for c in range(3))]
print(f"lost {m.mean():.3f} of the strip; of the lost: no number {no[m].mean():.3f}; the count off by a whole number and more {(abs(d[m & ~no]) > .75).mean() * (1 - no[m].mean()):.3f}, by a part of one {((abs(d[m & ~no]) <= .75) & (abs(d[m & ~no]) > .1)).mean() * (1 - no[m].mean()):.3f}; CT there: air (under 80) {(I[m] < 80).mean():.3f}, elsewhere {(I[~m] < 80).mean():.3f}")
E = {"sector edge": lambda: abs(((a * 64 + .5) % 1) - .5) / 64 * 2 * np.pi * r, "chunk edge": lambda: np.min([np.minimum(q[..., c] % 256, 256 - q[..., c] % 256) for c in range(3)], 0), "block edge": lambda: np.min([np.minimum(q[..., c] % 32, 32 - q[..., c] % 32) for c in (1, 2)], 0)}
for g, o in enumerate(((0, 0, 0), (18, 56, 96), (38, 114, 38), (56, 18, 134))): E[f"tile border, grid {g}"] = lambda o=o: np.min([np.minimum((q[..., c] + o[c]) % 154, 154 - (q[..., c] + o[c]) % 154) for c in (1, 2)], 0)
edge = m & (np.roll(K, 1, 0) | np.roll(K, -1, 0)); w = np.zeros(m.shape, bool)   # thin seams alone: lost runs of under 15 steps
for k in range(m.shape[1]):
    e = np.diff(np.r_[0, m[:, k].astype(int), 0]); s0, s1 = np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]
    for x, y in zip(s0, s1):
        if y - x < 15: w[(x + y) // 2, k] = True
for nm, f in E.items(): v = f(); print(f"{nm}: thin seams' middles within 8 voxels {(v[w] < 8).mean():.3f}, the strip as a whole {(v < 8).mean():.3f}; median distance {np.median(v[w]):.0f} against {np.median(v):.0f}")
print("thin seam middles:", w.sum(), "; there no number %.3f, off by a whole %.3f, air %.3f" % (no[w].mean(), (abs(d[w]) > .75).mean(), (I[w] < 80).mean()))
