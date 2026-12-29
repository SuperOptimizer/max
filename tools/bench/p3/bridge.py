"""bridge.py OUT LAY.npz [NP]: the ground a laid sheet (surfmap.py's map OUT, at .075 mm a pixel) has no patch for, carried through from the sides (docs/wsm.md, "The complete unwrap"): OUT.xyz.f4 filled, OUT.g.u8 = 1 there; only TEST in the place of NP: nothing written, the test alone. Run between surfmap.py's map and its scan.
Where: in each column between the sheet's lower and upper edge, these taken from the known ground and carried over gaps. How: at the rims the nearest place on the turns 1, 2 and 3 on and back; that shift in the plane is carried smoothly over the gap; the surface takes its steps from the sheets found there (the mean of the two sides, or one; the next turns first), is held weakly to the middle where both next turns are there, or no step at all where these are missing too, and which meets the known ground at every rim: least squares. At every second pixel; then between them.
Prints how much was bridged, with how many neighbours, and how far known ground would have been missed: the same done for strips of known ground 2, 8 and 30 mm wide taken out (OUT-bridge.npz); NOTEST=1 leaves that out (about half the time: run it later with TEST)"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter, map_coordinates, binary_dilation, maximum_filter1d, minimum_filter1d, median_filter, percentile_filter
from scipy.spatial import cKDTree
O, L = sys.argv[1:3]; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; CH, MG, D = 8192, 8192, 2; PX = Q * 18.724e-3; TEST = sys.argv[3:4] == ["TEST"]
from layfast import FAST, Solver
def harmonic(F, K, dom, it=60):   # smooth fill of F (h w c) where dom and not K: coarse to fine
    if min(F.shape[:2]) > 6 and not K[dom].all():
        a, b = F.shape[0] // 2 * 2, F.shape[1] // 2 * 2; k = K[:a, :b].reshape(a // 2, 2, b // 2, 2); n = k.sum((1, 3)); f = (F[:a, :b] * K[:a, :b, None]).reshape(a // 2, 2, b // 2, 2, -1).sum((1, 3)) / np.maximum(n, 1)[..., None]; c = harmonic(f.astype("f4"), n > 0, np.ones(n.shape, bool), it); y = np.minimum(np.arange(F.shape[0]) // 2, a // 2 - 1); x = np.minimum(np.arange(F.shape[1]) // 2, b // 2 - 1); F = np.where(K[..., None], F, c[y][:, x])
    elif not K.all(): F = np.where(K[..., None], F, (F * K[..., None]).sum((0, 1)) / max(K.sum(), 1))
    h_, w_, n_ = F.shape; P = np.pad(F, ((1, 1), (1, 1), (0, 0)), "edge"); B = max(1 << 16, 8 * w_ * n_) // (w_ * n_); free = np.repeat(~K[..., None], n_, 2); T = np.empty((min(B, h_), w_, n_), F.dtype)
    for _ in range(it if free.any() else 0):   # each point the mean of its four neighbours as they were: a few rows at a time, which stay in the processor's own memory
        old = P[0, 1:-1].copy()
        for y in range(0, h_, B):
            e = min(y + B, h_); t = T[:e - y]; np.add(P[y + 2:e + 2, 1:-1], P[y:e, 1:-1], out=t); np.add(P[y + 2, 1:-1], old, out=t[0]); t += P[y + 1:e + 1, 2:]; t += P[y + 1:e + 1, :-2]; t *= .25; old = P[e, 1:-1].copy(); np.copyto(P[y + 1:e + 1, 1:-1], t, where=free[y:e])
        P[0] = P[1]; P[-1] = P[-2]; P[:, 0] = P[:, 1]; P[:, -1] = P[:, -2]
    return P[1:-1, 1:-1].astype("f4")
def poisson(X, K, un, X0, code):   # un: to fill; X0, code: what the turns beside say, and which of them
    n = un.sum(); ix = np.full(un.shape, -1, "i4"); ix[un] = np.arange(n); B = np.zeros((n, 3)); dg = np.zeros(n); pairs = []
    for ax in (0, 1):
        s, t = [slice(None)] * 2, [slice(None)] * 2; s[ax], t[ax] = slice(0, -1), slice(1, None); s, t = tuple(s), tuple(t); a, b = ix[s], ix[t]; ok = (un[s] | un[t]) & (un[s] | K[s]) & (un[t] | K[t]); G = np.where(((code[s] == code[t]) & (code[s] > 0))[..., None], X0[t] - X0[s], 0); G = np.where(np.linalg.norm(G, axis=2, keepdims=True) > 2.5 * Q * D, 0, G)
        g = ok & (a >= 0) & (b >= 0); pairs.append((a[g], b[g])); np.add.at(dg, a[g], 1); np.add.at(dg, b[g], 1); np.add.at(B, a[g], -G[g]); np.add.at(B, b[g], G[g]); g = ok & (a >= 0) & (b < 0); np.add.at(dg, a[g], 1); np.add.at(B, a[g], X[t][g] - G[g]); g = ok & (a < 0) & (b >= 0); np.add.at(dg, b[g], 1); np.add.at(B, b[g], X[s][g] + G[g])
    a, b = (np.concatenate(v) for v in zip(*pairs)); dg = np.maximum(dg, 1e-6); hold = np.where(code[un] == 3, .1, 0); dg = dg + hold; B += hold[:, None] * X0[un]; x = X[un].astype("f8")   # between two sheets that are there: held to their middle
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import connected_components
    if n: l = connected_components(csr_matrix((np.ones(len(a), "i1"), (a, b)), (n, n)), False)[1]; tie = dg - np.bincount(a, minlength=n) - np.bincount(b, minlength=n); g = np.bincount(l, tie > .05)[l] == 0; dg[g] += 1e-3; B[g] += (tie[g] + 1e-3)[:, None] * x[g]   # a bit of a gap that touches no known ground and is held to nothing: any shift of it answers its equations as well, so it is held lightly to where it stood
    if FAST and n:   # by levels: a few hundredths of a cell from the exact answer at most places (the steps below stop up to 32 cells short of it), and many times faster
        S = Solver(np.c_[np.nonzero(un)[0], np.nonzero(un)[1], np.zeros(n)], a, b, np.ones(len(a), "c8"), d=dg, nt=int(min(1 + n // 400000, 8))); x[:, :2] = S(B[:, :2], x[:, :2], 1e-7, 1000)[0]; x[:, 2] = S(np.c_[B[:, 2], np.zeros(n)], np.c_[x[:, 2], np.zeros(n)], 1e-7, 1000)[0][:, 0]; return x
    from scipy.sparse import diags; A = diags(dg) - csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)); r = B - A @ x; z = r / dg[:, None]; p = z.copy(); rz = (r * z).sum(0); b0 = np.maximum(np.linalg.norm(r, axis=0), 1e-9)
    for i in range(3000):
        q = A @ p; al = rz / np.maximum((p * q).sum(0), 1e-30); x += al * p; r -= al * q
        if (np.linalg.norm(r, axis=0) < 1e-3 * b0).all(): break
        z = r / dg[:, None]; r2 = (r * z).sum(0); p = z + r2 / np.maximum(rz, 1e-30) * p; rz = r2
    return x
def fields(c):   # a window: known ground, turn count and height everywhere
    a, b = max(c * CH - MG, 0) // D * D, min(((c + 1) * CH + MG), w); X = np.array(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[::D, a:b:D]); K = np.isfinite(X[..., 0]); K &= (not TEST) | (np.array(np.memmap(O + ".g.u8", "u1", "r", shape=(h, w))[::D, a:b:D]) > 1); X[~K] = 0; g = (US >= a * Q + u0 - 64) & (US < b * Q + u0 + 64); i = ORD[g]; f = 4; hh, ww = -(-K.shape[0] // f), -(-K.shape[1] // f); py, px = ((U[i, 1] - v0) / Q / D / f).astype(int), ((U[i, 0] - u0) / Q - a) / D / f; px = px.astype(int); m = (py >= 0) & (py < hh) & (px >= 0) & (px < ww); k = py[m] * ww + px[m]; n = np.bincount(k, minlength=hh * ww); T = (np.bincount(k, Tn[i][m], hh * ww) / np.maximum(n, 1)).reshape(hh, ww); z = (np.bincount(k, xz[i][m], hh * ww) / np.maximum(n, 1)).reshape(hh, ww); return a, X, K, T, z, n.reshape(hh, ww) > 0
def beside(X, K, T, kn, S=8):   # known ground each S-th point: where in the plane the turns 1, 2 and 3 on and back lie: nearest in the scroll, then on along that sheet's own axes: {turn: shift (h/S w/S 2), known there}
    f = 4; C = X[S // 2::S, S // 2::S]; k = K[S // 2::S, S // 2::S].copy(); hh, ww = k.shape; Tf = harmonic(T[..., None].astype("f4"), kn, np.ones(kn.shape, bool), 20)[..., 0]; yy, xx = np.nonzero(k); py, px = yy * S + S // 2, xx * S + S // 2; t = Tf[np.minimum(py // f, Tf.shape[0] - 1), np.minimum(px // f, Tf.shape[1] - 1)]; P = X[py, px].astype("f8"); a = {s: (np.zeros((hh, ww, 2), "f4"), np.zeros((hh, ww), bool)) for s in (1, -1, 2, -2, 3, -3)}
    if len(P) < 50: return a
    tr = cKDTree(P); H, W = K.shape
    for lo in range(0, len(P), 20000):
        i = np.arange(lo, min(lo + 20000, len(P))); d, q = tr.query(P[i], k=min(220, len(P)), distance_upper_bound=46.); q = np.where(np.isfinite(d), q, i[:, None]); dt = t[q] - t[i][:, None]
        for s in a:
            e = np.where((abs(dt - s) < .3) & np.isfinite(d), d, np.inf); j = e.argmin(1); g = np.isfinite(e[np.arange(len(i)), j]) & (e[np.arange(len(i)), j] < 14 * abs(s) + 6); ii, jj = i[g], q[np.arange(len(i)), j][g]; y, x = py[jj], px[jj]; y0, y1, x0, x1 = np.maximum(y - 2, 0), np.minimum(y + 2, H - 1), np.maximum(x - 2, 0), np.minimum(x + 2, W - 1); ok = K[y0, x] & K[y1, x] & K[y, x0] & K[y, x1]; ev, eu = X[y1, x] - X[y0, x], X[y, x1] - X[y, x0]; D3 = P[ii] - P[jj]; un_ = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6); st = Q * D; du, dv = (D3 * un_(eu)).sum(1) / st, (D3 * un_(ev)).sum(1) / st; ok &= (abs(du) < 14) & (abs(dv) < 14); a[s][0][yy[ii[ok]], xx[ii[ok]]] = np.stack([y + dv - py[ii], x + du - px[ii]], 1)[ok]; a[s][1][yy[ii[ok]], xx[ii[ok]]] = True
    return a
def fill(X, K, un, T, z, kn, S=8):   # the points un of X (known where K)
    B = beside(X, K, T, kn, S); near = binary_dilation(un, iterations=2) & (un | K); yy, xx = np.nonzero(near); at = lambda F, y, x: map_coordinates(F, [y, x], order=1, mode="nearest"); X0 = np.zeros(X.shape, "f4"); code = np.zeros(K.shape, "i1"); Kf = K.astype("f4"); got = {}
    for s, (sh, k) in B.items():
        if not k.any(): got[s] = (np.zeros(len(yy), bool), np.zeros((len(yy), 3), "f4")); continue
        F = harmonic(sh, k, np.ones(k.shape, bool), 40); cy, cx = (yy - S // 2) / S, (xx - S // 2) / S; y_, x_ = yy + at(F[..., 0], cy, cx), xx + at(F[..., 1], cy, cx); ok = (at(Kf, y_, x_) > .99) & (y_ >= 0) & (x_ >= 0) & (y_ < K.shape[0]) & (x_ < K.shape[1]); got[s] = (ok, np.stack([at(X[..., j], y_, x_) for j in range(3)], 1))
    for m in (1, 2, 3):
        p, n = got[m], got[-m]; new = (code[yy, xx] == 0) & (p[0] | n[0]); both = p[0] & n[0] & (np.linalg.norm(p[1] - n[1], axis=1) < 60 * m); v = np.where(both[:, None], .5 * (p[1] + n[1]), np.where(p[0][:, None], p[1], n[1])); q = np.where(both, 3, np.where(p[0], 1, 2)) + 3 * (m - 1); X0[yy[new], xx[new]] = v[new]; code[yy[new], xx[new]] = q[new]
    if not un.any(): return np.zeros((0, 3)), code[un]
    st = harmonic(np.where(K[..., None], X, 0), K, un | K, 30); st[K] = X[K]; return poisson(st, K, un, X0, code), code[un]
def edges(K, rad=133):   # lower and upper edge of the sheet in each column, over gaps: only columns count that are filled about as high as those within 2 cm
    n = K.sum(0); y = np.arange(K.shape[0]); lo = np.where(n > 0, K.argmax(0), 0); hi = np.where(n > 0, K.shape[0] - 1 - K[::-1].argmax(0), 0); full = percentile_filter(np.where(n > 0, hi - lo, 0), 80, 2 * rad + 1, mode="nearest"); g = (n > 0) & (hi - lo > .7 * full); r = []
    if not g.any(): return np.zeros(K.shape, bool)
    for v, F, q in ((lo, minimum_filter1d, 15), (hi, maximum_filter1d, 85)): v = np.interp(np.arange(len(v)), np.nonzero(g)[0], v[g].astype("f8")); r.append(median_filter(F(v, 27), 27, mode="nearest"))
    return (y[:, None] >= r[0][None]) & (y[:, None] <= r[1][None])
def tests_(c, a, X, K, T, z, kn, dom, s, part):   # known ground taken out: how far off would it be. Twelve strips a window, part: one of them
    rng = np.random.default_rng(c)
    for j in range(part + 1): mm = (2., 8., 30.)[j // 4]; n = int(mm / PX / D); x_ = int(rng.integers(s.start, max(s.stop - n, s.start + 1)))
    k = K.copy(); k[:, x_:x_ + n] = False; t = K & ~k
    if t.sum() < .5 * n * dom[:, x_:x_ + n].sum(0).mean(): return []
    kk = kn.copy(); kk[:, x_ // 4:(x_ + n) // 4 + 1] = False; X2 = np.where(k[..., None], X, 0); v2, c2 = fill(X2, k, t, T, z, kk); e = np.linalg.norm(v2 - X[t], axis=1); lo_, hi_ = max(x_ - 150, 0), x_ + n + 150; Xw = np.where(K[..., None], X, np.nan)[:, lo_:hi_]; gu, gv = np.full_like(Xw, np.nan), np.full_like(Xw, np.nan); gu[:, 1:-1] = Xw[:, 2:] - Xw[:, :-2]; gv[1:-1] = Xw[2:] - Xw[:-2]; nr = np.cross(gu, gv); ln = np.linalg.norm(nr, axis=2); g_ = np.isfinite(ln) & (ln > 1e-3) & K[:, lo_:hi_]; nr = nr[g_] / ln[g_][:, None]; Pk = Xw[g_]; d_, j_ = cKDTree(Pk).query(v2, k=6); e2 = np.median(abs(((v2[:, None] - Pk[j_]) * nr[j_]).sum(2)), 1); return [(mm, np.median(e), np.quantile(e, .9), np.mean(c2 > 0), t.sum(), np.median(e2), np.quantile(e2, .9), np.mean(e2 < 3.5))]
def one(job):   # a window's bridges, or (part) one of its strips
    c, part = job
    a, X, K, T, z, kn = fields(c)
    if not K.any(): return c, 0, [], []
    dom = edges(K); us = np.nonzero(K.any(0))[0]; lo, hi = (0 - a) // D, (w - a) // D
    if c == 0: dom[:, :us[0]] = False
    if (c + 1) * CH >= w: dom[:, us[-1] + 1:] = False
    un = dom & ~K; X[~K] = 0; s = slice((c * CH - a) // D, (min((c + 1) * CH, w) - a) // D)
    if part is not None: return c, 0, [], tests_(c, a, X, K, T, z, kn, dom, s, part)
    v, code = fill(X, K, un, T, z, kn) if un.any() else (np.zeros((0, 3)), np.zeros(0, "i1")); Y = X.copy(); Y[un] = v; full = K | un; big = np.zeros(full.shape, "i1"); big[un] = code
    # to the map's own pixels: between the points, off the known ones by nothing
    M = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r+", shape=(h, w)); x0, x1 = c * CH, min((c + 1) * CH, w); P = np.array(M[:, x0:x1]); g = np.array(G[:, x0:x1]); need = ~np.isfinite(P[..., 0]); yy, xx = np.nonzero(need); fy, fx = yy / D, (xx + x0 - a) / D; ins = map_coordinates(full.astype("f4"), [fy, fx], order=1, mode="nearest") > .99; yy, xx, fy, fx = yy[ins], xx[ins], fy[ins], fx[ins]
    for j in range(3): P[yy, xx, j] = map_coordinates(Y[..., j], [fy, fx], order=1, mode="nearest")
    g[yy, xx] = 1; P.setflags(write=True); np.save(f"{O}.b{c}.npy", P); np.save(f"{O}.bg{c}.npy", g); return c, len(yy), np.bincount(big[:, s][un[:, s]], minlength=10).tolist(), []
if __name__ == "__main__":
    Z = np.load(L); m = Z["leaf"] == 0 if "leaf" in Z else np.ones(len(Z["U"]), bool); U = Z["U"][m].astype("f8"); Tn = Z["T"][m].astype("f8"); xz = Z["x"][m][:, 0].astype("f8"); ORD = np.argsort(U[:, 0]); US = U[ORD, 0]; n = -(-w // CH)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 and not TEST else 12) as p: R = list(p.imap_unordered(one, [(c, None) for c in range(n) if not TEST] + [(c, j) for c in range(1, n, 3) for j in range(12) if TEST or not "NOTEST" in os.environ], 1))
    M = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r+", shape=(h, w))
    for c, k, filled, _ in R:   # written only when all are done: each window and each test saw the known ground alone
        if k: M[:, c * CH:(c + 1) * CH] = np.load(f"{O}.b{c}.npy"); G[:, c * CH:(c + 1) * CH] = np.load(f"{O}.bg{c}.npy")
        for e in ("b", "bg") if filled else (): f = f"{O}.{e}{c}.npy"; os.path.exists(f) and os.remove(f)
    A = (PX / 10) ** 2; tot = sum(r[1] for r in R) * A; k = np.sum([r[2] for r in R if r[2]] or [[0] * 10], 0); TEST or print(f"bridged {tot:.0f} cm2 beside {(np.asarray(G) > 1).sum() * A:.0f} known; by the turns beside: both next {k[3] / k.sum():.3f}, one next {(k[1] + k[2]) / k.sum():.3f}, two or three off {k[4:].sum() / k.sum():.3f}, none {k[0] / k.sum():.3f}"); t = np.array([q for r in R for q in r[3]]); np.savez(O + "-bridge.npz", tests=t)
    for mm in np.unique(t[:, 0]) if len(t) else []: q = t[t[:, 0] == mm]; wt = q[:, 4]; print(f"  known strips {mm:.0f} mm wide taken out ({len(q)}): off the sheet itself by cells (the next sheet is 7 away) median {np.median(q[:, 5]):.1f}, 90 % {np.median(q[:, 6]):.1f}; under half way to the next sheet {(q[:, 7] * wt).sum() / wt.sum():.3f}; off the very place, along the sheet too: median {np.median(q[:, 1]):.1f}; with neighbours {np.mean(q[:, 3]):.2f}")
