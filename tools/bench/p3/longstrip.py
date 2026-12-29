"""longstrip.py CT.u8 PREFIX UMB.txt SEED N OUT [--z A,B] [--max VOXELS] [--conf C]: one sheet of the slab's field (uw vote's PREFIX.num.i16, .phi.i8; frame 640 x 6208 x 9152 at 11944, 2688, 704) followed both ways round the scroll by its number and laid flat: N places on papyrus drawn, the longest drawn out (it says so).
A row of points, one each 4 voxels of height; a step of 4 voxels along the sheet, each point then put back on its number at its own height; across the cut behind the centre line the number steps by one. A row without its number within 10 voxels takes its neighbours' place and is marked.
OUT.png: the CT's mean over 5 voxels across the sheet; purple: number not found; blue-green: the surface in air (docs/wsm.md, "Paris 3 again"). A strip ends where more than half of its rows are lost over 24 steps, or at the box's side. OUT.npz: points, found"""
import sys, numpy as np; from PIL import Image; from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
A = sys.argv[1:]; op = lambda k, d: A[A.index(k) + 1] if k in A else d; CT, PF, UM, seed, NS, OUT = A[:6]; S, O = (640, 6208, 9152), np.array((11944., 2688, 704)); h = tuple(v // 2 for v in S); za, zb = (int(v) - 11944 for v in op("--z", "12012,12504").split(",")); MX = int(op("--max", 6000)) // 4
ct, num, phi = np.memmap(CT, "u1", "r", shape=S), np.memmap(PF + ".num.i16", "i2", "r", shape=h), np.memmap(PF + ".phi.i8", "i1", "r", shape=h); U = np.loadtxt(UM); rng = np.random.default_rng(int(seed)); zz = np.arange(za + 2, zb - 2, 4.) + .5; cy, cx = (np.interp(zz + O[0], U[:, 0], U[:, c]) - O[c] for c in (1, 2)); R = len(zz); g = np.arange(-10, 10.5, 1.)
def fld(z, y, x):
    i = [np.floor(np.asarray(v) / 2).astype(int) for v in (z, y, x)]; ok = np.all([(q >= 0) & (q < k) for q, k in zip(i, h)], 0); i = tuple(np.clip(q, 0, k - 1) for q, k in zip(i, h)); n = num[i]; return np.where(ok & (n > -32768), n + phi[i] / 254., np.nan)
def onto(P, N, L):   # P (R, 3) moved along N to where the count is L (a row): the nearest crossing
    X = P[:, None] + N[:, None] * g[None, :, None]; v = fld(X[..., 0], X[..., 1], X[..., 2]) - L[:, None]; k = (v[:, :-1] * v[:, 1:] <= 0) & (abs(v[:, :-1] - v[:, 1:]) < .9); d = np.where(k, abs(g[:-1] + .5), 99.); b = d.argmin(1); a = np.arange(len(P)); dv = v[a, b] - v[a, b + 1]; return np.where(d.min(1) < 99, g[b] + np.where(dv != 0, v[a, b] / np.where(dv != 0, dv, 1), 0), np.nan)
def fill(o, w=5):   # smoothed over the rows, the lost ones from their neighbours
    k = np.isfinite(o); return gaussian_filter1d(np.where(k, o, 0), w) / np.maximum(gaussian_filter1d(k * 1., w), 1e-6) if k.any() else np.zeros(len(o))
def flat(v): v = v.copy(); v[:, 0] = 0; return v / (np.linalg.norm(v, axis=1)[:, None] + 1e-9)
def sm(v, w): return np.stack([gaussian_filter1d(v[:, c], w) for c in range(3)], 1)
def over(A, B): return STEP * np.where(((A[:, 1] - cy) * (B[:, 1] - cy) <= 0) & (B[:, 2] < cx), np.sign(A[:, 1] - B[:, 1]), 0)   # the number's step where a row goes over the cut behind the centre line
def follow(P0, T0, L0, way):   # every row keeps its own height: a step along the sheet's level line there; rows that run ahead of each other are slid back until the rows' own direction is square to the step
    P, T, L = P0.copy(), flat(T0 * way), L0.copy(); out, okk = [], []; lost = 0
    for s in range(MX):
        Pn = P + T * 4; L = L + over(P, Pn); H = np.stack([np.zeros(R), -T[:, 2], T[:, 1]], 1); o = onto(Pn, H, L)
        k = np.isfinite(o); m = fill(o); k &= abs(np.nan_to_num(o) - m) < 6; P1 = Pn + H * np.where(k, np.nan_to_num(o), m)[:, None]; L = L + over(Pn, P1); Pn = P1; out.append(Pn); okk.append(k); lost = lost + 1 if k.mean() < .5 else 0
        if lost > 24 or Pn[:, 1:].min() < 12 or (Pn[:, 1] > S[1] - 12).any() or (Pn[:, 2] > S[2] - 12).any(): break
        T = flat(sm(Pn - (out[-8] if len(out) >= 8 else P0), 4)); d = np.r_[0, np.cumsum((np.diff(sm(Pn, 2), axis=0) * (T[1:] + T[:-1]) / 2).sum(1))]; P = Pn - T * (np.clip((d - d[mid]) * .08, -2, 2) + ((Pn - sm(Pn, 3)) * T).sum(1) * .5)[:, None]; L = L + over(Pn, P)
    n = len(out) - (lost if lost > 24 else 0); return out[:n], okk[:n]
STEP = int(op("--sense", -1)); best = None; mid = R // 2; tries = 0; done = 0
while done < int(NS) and tries < 4000:
    tries += 1; y, x = rng.uniform(200, S[1] - 200), rng.uniform(200, S[2] - 200); p = np.array([zz[mid], y, x])
    if ct[int(p[0]) - 1:int(p[0]) + 2, int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2].mean() < 95: continue
    q = p[:, None] + np.stack(np.meshgrid(*[np.arange(-12, 13, 4.)] * 3, indexing="ij")).reshape(3, -1); v = fld(*q); k = np.isfinite(v)
    if k.sum() < 250: continue
    N = np.linalg.lstsq(np.c_[(q - p[:, None]).T[k], np.ones(k.sum())], v[k], rcond=None)[0][:3]; w = np.linalg.norm(N)
    if not .02 < w < .2: continue
    N /= w; L = float(np.round(fld(*p))); o = onto(p[None], N[None], np.array([L]))[0]
    if not np.isfinite(o) or abs(N[0]) > .9: continue
    done += 1; p = p + N * o; p[0] = zz[mid]; P = np.full((R, 3), np.nan); P[mid] = p   # the first row of points: up and down from the place
    for way in (1, -1):
        c, up, nn = p.copy(), np.array([1., 0, 0]) - N[0] * N, N.copy(); up /= np.linalg.norm(up); r = mid; hist = [p]
        while 0 <= r + way < R:
            r += way; e = c + up * way * (4 / max(up[0], .15)); nh = flat(nn[None])[0]; o = onto(e[None], nh[None], np.array([L]))[0]; c = e + nh * (o if np.isfinite(o) and abs(o) < 8 else 0); P[r] = c; hist.append(c); b = hist[-6] if len(hist) > 5 else p; u = (c - b) * way; u /= np.linalg.norm(u) + 1e-9; up = u if u[0] > .15 else up; nn = nn - (nn @ up) * up; nn /= np.linalg.norm(nn)
    T = np.cross(np.tile(N, (R, 1)), np.gradient(P, axis=0)); T /= np.linalg.norm(T, axis=1)[:, None]; f, fo = follow(P, T, np.full(R, L), 1); b, bo = follow(P, T, np.full(R, L), -1); Q = b[::-1] + [P] + f; K = bo[::-1] + [np.ones(R, bool)] + fo; score = np.sum(K) / R; dq = np.linalg.norm(np.diff(np.array(Q), axis=1), axis=2); print(f"start {done}: number {L:.0f}, tilt {np.degrees(np.arcsin(abs(N[0]))):.0f}, {len(Q) * 4} voxels ({len(Q) * 4 * 9.362e-4:.2f} cm), number found {np.mean(K):.3f}, rows apart {dq.mean():.1f} (99 %: {np.quantile(dq, .99):.1f})", flush=True)
    if best is None or score > best[0]: best = (score, np.array(Q), np.array(K), done)
_, Q, K, wh = best; np.savez_compressed(OUT + ".npz", points=Q.astype("f4") + O.astype("f4"), found=K); M = Q.shape[0]; dz = np.linalg.norm(np.diff(Q, axis=1), axis=2).mean(); sc = dz / 4; HH = int((R - 1) * dz); G = np.meshgrid(np.arange(HH) / dz, np.arange(4 * (M - 1)) / 4, indexing="ij"); X = np.stack([map_coordinates(Q[..., c].T, G, order=1) for c in range(3)]); tu = np.gradient(X, axis=2); tv = np.gradient(X, axis=1); N = np.cross(tu, tv, axis=0); N = np.stack([gaussian_filter(c, 6) for c in N]); N /= np.linalg.norm(N, axis=0) + 1e-9; I = np.zeros(G[0].shape, "f4")
for e in range(-2, 3): I += ct[tuple(np.clip(np.floor(X[c] + N[c] * e).astype(int), 0, S[c] - 1) for c in range(3))] / 5.
bad = map_coordinates((~K).T.astype("f4"), G, order=1) > .5; air = (gaussian_filter(I, 3) < 80) & ~bad; J = np.repeat(np.clip(I * 1.5, 0, 255).astype("u1")[..., None], 3, 2); Image.fromarray(J).save(OUT + "-plain.png"); J[air] = (0, 60, 70); J[bad] = (60, 0, 90); Image.fromarray(J).save(OUT + ".png"); print(f"drawn: start {wh}, the longest of {done}: {M * 4 * 9.362e-4:.2f} cm x {HH * 9.362e-4:.2f} cm; number found {K.mean():.3f}, of it in air {air.sum() / (~bad).sum():.3f}")
