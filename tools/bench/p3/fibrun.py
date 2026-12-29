"""fibrun.py OUT LAY.npz [N]: do the fibres along the strip tell a sheet from its neighbours over centimetres (docs/wsm.md, "Fibres across a wall")? In a laid strip whose fibres lie along it (laysheet.py with FIB; fibreslant.py was run on OUT), N tiles (20000) of 4.8 mm height and 3 mm length on known ground: the scan less its mean and over its spread within .9 mm, averaged along the tile's own slant: a profile across the fibres (finer than .9 mm). Its likeness to the profile a distance on along the same sheet, the best of shifts up to .15 mm and 3 degrees, against the same at the same place one count up and one down. All with met links on one part between.
Prints for each distance: the likeness on the own sheet, on the neighbours, at random; how often the own sheet beats one neighbour; the same with tiles over one another added up (heights of 1, 2, 4 cm)"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import uniform_filter, gaussian_filter1d as g1
from scipy.spatial import cKDTree
O, L = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 20000; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; px = Q * 2 * 9.362e-3
H, W, ST = 64, 40, 8; DS = [3.5, 6, 12, 25, 50, 100]; I = np.memmap(O + ".ct.u8", "u1", "r", shape=(h, w)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); Z = np.load(L); S = np.load(O + "-slant.npz")
A = np.zeros((h // 32 + 3, w // 32 + 3), "f4"); A[S["at"][:, 0] // 32, S["at"][:, 1] // 32] = np.where(S["sure"] > 6, S["slant"], 0)
P = np.asarray(X[ST // 2::ST, ST // 2::ST]); g = np.isfinite(P[..., 0]) & (np.asarray(G[ST // 2::ST, ST // 2::ST]) >= 2); py, px_ = np.nonzero(g); P = P[g]; lf = Z["leaf"] == 0 if "leaf" in Z else np.ones(len(Z["U"]), bool); d, i = cKDTree((Z["U"][lf] - [u0, v0]) / Q).query(np.stack([px_, py], 1) * ST + ST // 2, workers=16); T = Z["T"][lf][i]; PT = Z["whole"][lf][i]; IX = np.full(g.shape, -1); IX[py, px_] = np.arange(len(P))
TR = [cKDTree(np.c_[P, T * 200.])]   # a turn as far as 200 cells
def prof(v, u, s, m):   # rows v - m .. v + H + m, a tile from u on, each column let down by the slant
    c = np.arange(W); r = v - m + np.arange(H + 2 * m)[:, None] + np.rint((c - W / 2) * np.tan(np.radians(s))).astype(int)[None]
    if r.min() < 7 or r.max() >= h - 7 or u < 7 or u + W + 7 > w: return None
    a, b = r.min() - 7, r.max() + 8; i = np.array(I[a:b, u - 7:u + W + 7], "f4"); k = np.array(G[a:b, u - 7:u + W + 7]) >= 2; k &= i > 0
    if k[7:-7, 7:-7].mean() < .85: return None
    q = np.maximum(uniform_filter(k.astype("f4"), 13), .05); mu = uniform_filter(i * k, 13) / q; sd = np.sqrt(np.maximum(uniform_filter((i - mu) ** 2 * k, 13) / q, 16)); n = np.clip((i - mu) / sd, -2, 2) * k; p = n[r - a, c + 7].mean(1); return p - g1(p, 8)
def grade(v, u): return (np.asarray(G[v:v + H, u:u + W]) == 3).mean()
def like(p, q, m):   # the best shift
    p = (p - p.mean()) / max(p.std(), 1e-6); V = np.lib.stride_tricks.sliding_window_view(q, H); V = (V - V.mean(1, keepdims=True)) / np.maximum(V.std(1, keepdims=True), 1e-6); return (V @ p).max() / H
def one(j):
    rng = np.random.default_rng(j); o = []; k = rng.integers(len(P)); v, u = py[k] * ST - H // 2, px_[k] * ST - W // 2; s = A[max(v, 0) // 32, max(u, 0) // 32]; p = prof(v, u, s, 0) if v >= 0 and u >= 0 else None
    if p is None: return o
    for e, D in enumerate(DS):
        u2 = u + int(D / px); cu = (u2 + W // 2) // ST
        if cu >= IX.shape[1] or IX[py[k], cu] < 0: continue
        l = IX[py[k], px_[k]:cu + 1]; k2 = IX[py[k], cu]
        if (l < 0).any() or PT[k2] != PT[k]: continue
        m = int((.15 + D * np.tan(np.radians(3))) / px); r = []
        for dt in (0, 1, -1, None):
            if dt == 0: vv, uu = v, u2
            elif dt is None: t = rng.integers(len(P)); vv, uu = py[t] * ST - H // 2, px_[t] * ST - W // 2
            else:
                dd, t = TR[0].query(np.r_[P[k2], (T[k2] + dt) * 200.]); 
                if dd > 60 or abs(T[t] - T[k2] - dt) > .1: r.append(np.nan); continue
                vv, uu = py[t] * ST - H // 2, px_[t] * ST - W // 2
            q = prof(vv, uu, A[max(vv, 0) // 32, max(uu, 0) // 32], m) if vv >= 0 and uu >= 0 else None; r.append(np.nan if q is None else like(p, q, m))
        if np.isfinite(r[0]) and np.isfinite(r[1:3]).any(): o.append([e, k] + r + [grade(v, u), grade(v, u2)])
    return o
if __name__ == "__main__":
    with Pool(32) as p: R = np.array([q for r in p.imap_unordered(one, range(N), 50) for q in r])
    np.save(O + "-fibrun.npy", R); print(f"{len(P)} places, {N} tiles tried")
    for e, D in enumerate(DS):
        q = R[R[:, 0] == e][:, 2:]; n = np.nanmean(q[:, 1:3], 1); d = q[:, 0] - n; rng = np.random.default_rng(1); one_ = np.where(np.isfinite(q[:, 1]), q[:, 1], q[:, 2]); t = f"{D} mm on: {len(q)} tiles; own {np.mean(q[:, 0]):.3f}, neighbours {np.nanmean(q[:, 1:3]):.3f}, random {np.nanmean(q[:, 3]):.3f}; own beats one neighbour {np.mean(q[:, 0] > one_):.3f}; d' {d.mean() / d.std():.2f}"
        for m in (2, 4, 8, 32): z = rng.permutation(len(d))[:len(d) // m * m].reshape(-1, m); t += f"; {m} tiles {np.mean(d[z].mean(1) > 0):.3f}"
        print(t, flush=True)
        if D > 6: continue
        full = None   # what is over the neighbours' likeness, against trusted ground: were every place right and its fibres as plain, 1
        for nm, z in (("both trusted", (q[:, 4] > .8) & (q[:, 5] > .8)), ("one of them", (q[:, 4] > .8) != (q[:, 5] > .8)), ("none", (q[:, 4] < .8) & (q[:, 5] < .8))): x = d[z]; full = full or x.mean(); print(f"   {nm}: {z.sum()} tiles, over the neighbours by {x.mean():.3f} +- {x.std() / max(z.sum(), 1) ** .5:.3f}: {x.mean() / full:.2f} of trusted ground's; own beats one neighbour {np.mean(q[z, 0] > one_[z]):.3f}", flush=True)
