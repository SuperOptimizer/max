"""bandscore.py BOX: rule 2 of docs/wsm.md, "Sheets without horizontal rays": of the papyrus (CT directions with planarity over .5 and density over a gap's), the share with a surface within a quarter of the local spacing (ufsm's) along the CT's own normal, its direction within 20 degrees of the CT's; old and new surfaces alike as points about 2 voxels apart with normals.
The half-spacing share is capped at 1 by its nature. For the quarter: a perfect set of evenly spaced sheets gives .50 here (a point may lie up to half a spacing away): shares are printed over that. Then the turns counted along the normal over 48 voxels against ufsm's density: lost under 3/4, added over 5/4 (only the new field can be read that way everywhere)"""
import sys, numpy as np
from scipy.ndimage import map_coordinates
D = sys.argv[1]; B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; o = np.array(B[::2]); n = tuple(np.array(B[1::2]) - o); h = tuple(v // 2 for v in n); N = np.load(D + "/norm.npy")
a, b = ((N[:, c].astype("f4") - 1) / 127 - 1 for c in (0, 1))
nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); nv /= np.linalg.norm(nv, axis=0); pl = N[:, 2] / 255.; ok = (N[:, 0] > 0) & (pl > .5)
g = lambda k: np.memmap(f"{D}/fit-{k}.u8", np.uint8, "r", shape=h)[2::4, 1::2, 1::2].astype("f4")
t1, t2, t3, t4, t5 = (g(k) / 255 for k in ("t1", "t2", "t3", "t4", "t5")); sp = g("sp"); q = nv[0] ** 2 * (1 - t1 - t2).clip(0, 1) + nv[1] ** 2 * t1 + nv[2] ** 2 * t2 + 2 * (nv[0] * nv[1] * (t3 - .5) + nv[0] * nv[2] * (t4 - .5) + nv[1] * nv[2] * (t5 - .5)); den = np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0); sure = np.hypot(g("pc") - 128, g("ps") - 128) / 127
ok &= (den > 1 / 45) & (den < 1 / 6); z, y, x = np.nonzero(ok); C = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.]); m = ((C > 26) & (C < np.array(n)[:, None] - 26)).all(0); m &= np.random.default_rng(3).random(len(m)) < 2e5 / max(m.sum(), 1); z, y, x, C = z[m], y[m], x[m], C[:, m]; V = nv[:, z, y, x]; d = den[z, y, x]; su = sure[z, y, x]; lean = np.degrees(np.arcsin(abs(V[0]).clip(0, 1)))
def grid(P, Q):   # the points with their normals on a 2-voxel grid (one a cell)
    G = np.full(h, -1, np.int32); i = np.floor(P / 2).astype(int); k = ((i >= 0) & (i < np.array(h)[:, None])).all(0); G[tuple(i[:, k])] = np.nonzero(k)[0]; return G
def share(P, Q):
    G = grid(P, Q); hit = np.zeros(len(d), bool); near = np.zeros(len(d), bool); full = np.zeros(len(d), bool); lim = .25 / d
    t = np.cross(V.T, np.where(abs(V[0]) > .7, 1, 0)[:, None] * [0, 0, 1.] + np.where(abs(V[0]) > .7, 0, 1)[:, None] * [1., 0, 0]).T; t /= np.linalg.norm(t, axis=0); t2 = np.cross(V.T, t.T).T
    for l in (0 * t, 2 * t, -2 * t, 2 * t2, -2 * t2):   # and 2 voxels to the side: a cell the surface passes need not hold a point
        for s in np.arange(-23, 23.1, 1.):
            i = np.floor((C + V * s + l) / 2).astype(int); k = G[tuple(i)]; f = k >= 0; e = np.zeros(len(d)); e[f] = abs(((P[:, k[f]] - C[:, f]) * V[:, f]).sum(0)); c = np.zeros(len(d)); c[f] = abs((Q[:, k[f]] * V[:, f]).sum(0)); c = c > np.cos(np.radians(20)); full |= f & c & (e <= 2 * lim); f &= e <= lim; near |= f; hit |= f & c
    return full, hit
def old():
    O = np.load(D + "/old.npy").astype("f8"); L = {}
    for r, (zz, yy, xx, no, t) in enumerate(O): L.setdefault((int(zz) // 8, int(no), int(t)), r)
    P, Q = [], []
    I = [(r, L.get((k[0] + 1, k[1], k[2]), -1), L.get((k[0], k[1], k[2] + 1), -1)) for k, r in L.items()]; I = np.array([i for i in I if min(i) >= 0]); X = O[:, :3] - o; p, u, v = X[I[:, 0]], X[I[:, 1]] - X[I[:, 0]], X[I[:, 2]] - X[I[:, 0]]; f = (np.linalg.norm(u, axis=1) < 48) & (np.linalg.norm(v, axis=1) < 24); p, u, v = p[f], u[f], v[f]; w = np.cross(u, v); w /= np.linalg.norm(w, axis=1)[:, None] + 1e-9
    seen = np.zeros(h, bool)
    for a_ in np.arange(0, 1, 1 / 24):
        for b_ in np.arange(0, 1, 1 / 6): c_ = p + a_ * u + b_ * v; i = np.floor(c_ / 2).astype(int); k = ((i >= 0) & (i < np.array(h))).all(1); k[k] = ~seen[tuple(i[k].T)]; seen[tuple(i[k].T)] = True; P.append(c_[k]); Q.append(w[k])
    return np.concatenate(P).T, np.concatenate(Q).T
Z = np.load(D + "/v3.npz"); num = Z["num"]; phi = Z["phi"].astype("f4") / 254; S = np.where(num > -32768, num + phi, np.nan)
def new():
    P, Q = [], []; wr = lambda q: q - np.rint(q); G = [np.gradient(np.nan_to_num(S), axis=a_).astype("f4") for a_ in range(3)]
    for ax in range(3):
        A = tuple(slice(0, -1) if v == ax else slice(None) for v in range(3)); E = tuple(slice(1, None) if v == ax else slice(None) for v in range(3)); u, v = S[A], S[E]; i = np.nonzero((np.floor(u) != np.floor(v)) & (abs(u - v) < .9)); c = np.maximum(np.floor(u[i]), np.floor(v[i])); t = (c - u[i]) / (v[i] - u[i]); p = np.stack(i).astype("f8") * 2 + 1; p[ax] += 2 * t; w = np.stack([G[q_][A][i] for q_ in range(3)]); w /= np.linalg.norm(w, axis=0) + 1e-9; P.append(p); Q.append(w)
    return np.concatenate(P, 1), np.concatenate(Q, 1)
Ro, Rn = share(*old()), share(*new()); cl = [(0, 30), (30, 45), (45, 60), (60, 75), (75, 90)]; blk = z // 18 * 100 + y // 36   # (error: blocks of 144 voxels)
def se(v, k): u = np.unique(blk[k], return_inverse=True)[1]; c = np.bincount(u); s = np.bincount(u, v[k]); r = s.sum() / c.sum(); return (((s - r * c) ** 2).sum()) ** .5 / c.sum()
W = np.zeros(len(d)); cnt = np.zeros(len(d)); fld = np.zeros(len(d), bool)
def tr(p): i = np.rint((p - 1) / 2).astype(int); return tuple(np.clip(i[c], 0, h[c] - 1) for c in range(3))
fld[:] = True; prev = S[tr(C - V * 24)]; T = np.zeros(len(d)); T0 = prev
end = S[tr(C + V * 24)]; f = np.isfinite(prev) & np.isfinite(end); r = np.where(f, abs(end - prev) / (48 * d), np.nan)
Zs = lambda k, v: f"{v[k].mean():.3f}+-{2 * se(v * 1., k):.3f}"
print("covered: papyrus with a surface within HALF the spacing and 20 degrees, at most 1; quarter: within a quarter, a perfect set gives 1.00, more is too dense or the measure's slack; too few / too many turns along the normal (new field): under 3/4, over 5/4 of ufsm's")
print("lean       papyrus  covered: old        new            quarter: old  new   no field  too few  too many")
for lo, hi in cl + [(60, 90), (0, 90)]:
    for nm, k in (("", (lean >= lo) & (lean < hi)), (" sure", (lean >= lo) & (lean < hi) & (su > .2))):
        if k.sum() < 200: continue
        kf = k & f; print(f"{lo:2d}-{hi:2d}{nm:5s} {k.mean():6.3f}   {Zs(k, Ro[0])}  {Zs(k, Rn[0])}   {2 * Ro[1][k].mean():.3f} {2 * Rn[1][k].mean():.3f}     {1 - f[k].mean():.3f}     {(r[kf] < .75).mean():.3f}    {(r[kf] > 1.25).mean():.3f}")
