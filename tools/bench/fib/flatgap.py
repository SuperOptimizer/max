"""flatgap.py DIR LINES.npz C0 C1 OWN OTHER..: why a flat line breaks (docs/fibre.md, 13, mending): at every join over a break between columns C0 and C1 the 2D net's centre field and the grey at the strip's own depth OWN and at the OTHER depths (flatdraw.py, flatnet.py). ours: the fibre goes on at another depth; crack: no papyrus at any; covered: papyrus without a fibre; seen: the net has it at our depth after all. The same .6 mm up and down is chance. Writes DIR/gaps.npz"""
import sys, numpy as np
from scipy.ndimage import maximum_filter1d
D, F, C0, C1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); E = sys.argv[5:]; h, w = np.load(D + "/ground.npz")["X"].shape[:2]; H, W = h * 8, w * 8
P = [np.memmap(f"{D}/pic{e}.u8", "u1", "r", shape=(H, W))[:, C0 * 8:C1 * 8] for e in E]; S = [np.memmap(f"{D}/seen{e}.u8", "u1", "r", shape=(2, H, W))[0][:, C0 * 8:C1 * 8] for e in E]; S = [maximum_filter1d(np.asarray(s), 13, axis=0) for s in S]; Z = np.load(F); off, Q, J = Z["off"], Z["P"].astype("f8"), Z["J"]; Q[:, 0] -= C0 * 8
c = np.asarray(P[0]); c = c[:, :c.shape[1] // 64 * 64].reshape(H // 64, 64, -1, 64).mean((1, 3)); air = np.percentile(c[c > 1], .5)
busy = np.zeros(c.shape, bool); M = np.zeros((H // 8, (C1 - C0)), bool)
for i in np.flatnonzero(Z["good"]): q = Q[off[i]:off[i + 1]]; x = np.arange(q[0, 0], q[-1, 0], 4); y = np.interp(x, q[:, 0], q[:, 1]); k = (x >= 0) & (x < (C1 - C0) * 8); M[(y[k] / 8).astype(int), (x[k] / 8).astype(int)] = 1
def read(a, b, wd):   # [depths, 2]: centre, grey over the middle half
    n = max(3, int(np.hypot(*(b - a)))); t = np.linspace(.25, .75, n)[:, None]; p = np.rint(a + (b - a) * t).astype(int); x, y = p.T; o = np.arange(-int(wd / 3), int(wd / 3) + 1); return np.array([[s[y, x].mean() / 255, np.mean([g[y + d, x] for d in o])] for s, g in zip(S, P)])
R = []; C = []
for a, ea, b, eb in J:
    u, v = (Q[off[i + 1] - 1 if e else off[i]] for i, e in ((a, ea), (b, eb)))
    if min(u[0], v[0]) < 32 or max(u[0], v[0]) >= (C1 - C0) * 8 - 32 or min(u[1], v[1]) < 100 or max(u[1], v[1]) > H - 100: continue
    wd = (u[2] + v[2]) / 2; f = []
    for i, e in ((a, ea), (b, eb)): q = Q[off[i]:off[i + 1]]; q = q[-4:] if e else q[:4]; x, y = np.clip(np.rint(q[:, :2]).astype(int).T, 0, [[P[0].shape[1] - 1], [H - 1]]); f.append(np.mean([P[0][y + d, x] for d in range(-int(wd / 3), int(wd / 3) + 1)]))
    r = read(u[:2], v[:2], wd); R.append(np.r_[u[:2], v[:2], wd, np.mean(f), r[:, 0], r[:, 1]])
    for s in (-64, 64):
        m = (u + v) / 2; y, x = int((m[1] + s) / 8), int(m[0] / 8)
        if not M[y - 4:y + 5, max(x - 6, 0):x + 7].any(): z = read(u[:2] + [0, s], v[:2] + [0, s], wd); C.append(np.r_[u[:2], v[:2], wd, np.mean(f), z[:, 0], z[:, 1]])
R, C = np.array(R), np.array(C); n = len(E); np.savez(D + "/gaps.npz", R=R, C=C, E=E, air=air)
def sort(R): c, g = R[:, 6:6 + n], R[:, 6 + n:]; half = (air + R[:, 5]) / 2; seen = c[:, 0] >= .4; ours = ~seen & (c[:, 1:].max(1) >= .4); crack = ~seen & ~ours & (g.max(1) < half); return seen, ours, crack, ~(seen | ours | crack)
L = np.hypot(R[:, 2] - R[:, 0], R[:, 3] - R[:, 1]) * .009362; bl = (R[:, 0] // 1024 * 10 + R[:, 1] // 1024).astype(int); rr = np.random.default_rng(0); u = np.unique(bl); boot = lambda v: np.std([v[np.concatenate([np.flatnonzero(bl == b) for b in rr.choice(u, len(u))])].mean() for _ in range(200)])
print(f"{len(R)} gaps, length middle {np.median(L):.2f} mm, 90th {np.percentile(L, 90):.2f}; air {air:.0f}, fibre at the ends {np.median(R[:, 5]):.0f}"); a, b = sort(R), sort(C)
for t, x, y in zip(("seen", "ours", "crack", "covered"), a, b): print(f"   {t}: {x.mean():.3f} +- {boot(x):.3f}, chance {y.mean():.3f} ({len(y)} places); gap length middle {np.median(L[x]) if x.any() else 0:.2f} mm")
print("   the net's word (middle half of the gap) by depth:", *[f"{e}: {R[:, 6 + i].mean():.2f} (.4 and more {np.mean(R[:, 6 + i] >= .4):.2f}, chance {np.mean(C[:, 6 + i] >= .4):.2f})" for i, e in enumerate(E)]); print("   grey by depth:", *[f"{e}: {np.median(R[:, 6 + n + i]):.0f}" for i, e in enumerate(E)])
