"""fibpat.py OUT RAWDIR [NP]: the fibres' pattern on an unwrapped strip (surfmap.py's map OUT, scanned, fibreslant.py run), kept for comparing one place with another (docs/wsm.md, "Fibres across a gap"): the scan at 11 depths, a cell (19 um) apart, on a grid of 37 um; less its mean and over its spread within .9 mm; averaged over 1.5 mm along the local direction of the fibres.
OUT-pat0.i1 (columns, depths, rows): horizontal fibres, a column each .75 mm; OUT-pat1.i1 (rows, depths, columns): upright ones, a row each .75 mm; in 1/60; -128: under .7 of the segment on ground. OUT-pat.txt: sizes. Raw chunks of level 3 (onepiece.py fetch)"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import uniform_filter, map_coordinates
O, RAW = sys.argv[1:3]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 16; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); ND, W, M, CS, SG = 11, 1000, 24, 20, 20   # W, M: map pixels; CS: a column each so many fine pixels; SG: half a segment
S = np.load(O + "-slant.npz"); A = np.zeros((h // 32 + 3, w // 32 + 3), "f4"); A[S["at"][:, 0] // 32, S["at"][:, 1] // 32] = np.where(S["sure"] > 6, S["slant"], 0); H2, C2, R2 = 2 * h, 2 * w // CS, 2 * h // CS
def chunk(k, C):
    if k not in C:
        if len(C) > 300: C.pop(next(iter(C)))
        f = f"{RAW}/{k[0]}_{k[1]}_{k[2]}"; C[k] = np.fromfile(f, "u1").reshape(128, 128, 128) if os.path.exists(f) and os.path.getsize(f) == 1 << 21 else np.zeros((128, 128, 128), "u1")
    return C[k]
def one(c):
    a, b = c * W - M, min((c + 1) * W + M, w); lo = max(a, 0); P = np.asarray(X[:, lo:b]); g = (np.asarray(G[:, lo:b]) >= 1) & np.isfinite(P[..., 0])
    if g.mean() < .01: return
    P = np.where(g[..., None], P, np.nan); f = lambda q: np.repeat(np.repeat(q, 2, 0), 2, 1); gu, gv = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(gu, gv); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); d = np.tile([-.25, .25], P.shape[1])[None, :, None], np.tile([-.25, .25], P.shape[0])[:, None, None]; Y = f(P) + d[0] * f(gu) + d[1] * f(gv); N = f(n); ok = np.isfinite(Y[..., 0]) & np.isfinite(N[..., 0]); q0 = Y[ok]; nn = N[ok]; C = {}; al = f(np.repeat(np.repeat(A, 32, 0), 32, 1)[:h, lo:b]); tn = np.tan(np.radians(al)); hh, ww = ok.shape
    cols = np.arange(c * W * 2 // CS, min((c + 1) * W, w) * 2 // CS); cx = cols * CS + CS // 2 - 2 * lo; rows = np.arange(R2); ry = rows * CS + CS // 2; d = np.arange(-SG, SG + 1, 2.); x0, x1 = 2 * c * W - 2 * lo, 2 * min((c + 1) * W, w) - 2 * lo; xs = np.arange(x0, x1)
    k0 = np.memmap(O + "-pat0.i1", "i1", "r+", shape=(C2, ND, H2)); k1 = np.memmap(O + "-pat1.i1", "i1", "r+", shape=(R2, ND, 2 * w))
    vy, vx = np.arange(H2)[:, None, None] + tn[:, cx][..., None] * d, np.broadcast_to(cx[None, :, None] + d, (H2, len(cx), len(d))); hy, hx = np.broadcast_to(ry[:, None, None] + d, (len(ry), len(xs), len(d))), xs[None, :, None] - tn[ry][:, xs][..., None] * d
    for z in range(ND):
        q = np.maximum(q0 + (z - ND // 2) * nn, 0).astype("i4"); key = q >> 7; kk = (key[:, 0].astype("i8") << 24) + (key[:, 1] << 12) + key[:, 2]; o = np.argsort(kk, kind="stable"); cut = np.nonzero(np.r_[True, np.diff(kk[o]) != 0])[0]; v = np.zeros(len(q), "f4"); r = q & 127
        for i0, i1 in zip(cut, np.r_[cut[1:], len(o)]): i = o[i0:i1]; v[i] = chunk(tuple(key[i[0]].tolist()), C)[r[i, 0], r[i, 1], r[i, 2]]
        I = np.zeros((hh, ww), "f4"); I[ok] = v; m = (I > 0).astype("f4"); q = np.maximum(uniform_filter(m, 25), .05); mu = uniform_filter(I, 25) / q; sd = np.sqrt(np.maximum(uniform_filter((I - mu) ** 2 * m, 25) / q, 16)); J = np.clip((I - mu) / sd, -2, 2) * m
        for ax, (y, x) in enumerate(((vy, vx), (hy, hx))):
            t = [y.ravel(), x.ravel()]; p = map_coordinates(J, t, order=1, mode="constant").reshape(y.shape).sum(2); e = map_coordinates(m, t, order=1, mode="constant").reshape(y.shape).sum(2); p = np.where(e > .7 * len(d), np.clip(np.rint(60 * p / np.maximum(e, 1)), -127, 127), -128).astype("i1")
            if ax == 0: k0[cols[0]:cols[-1] + 1, z] = p.T
            else: k1[:, z, 2 * c * W:2 * c * W + len(xs)] = p
if __name__ == "__main__":
    for e, s in (("0", (C2, ND, H2)), ("1", (R2, ND, 2 * w))): m = np.memmap(O + f"-pat{e}.i1", "i1", "w+", shape=s); m[:] = -128; m.flush(); del m
    open(O + "-pat.txt", "w").write(f"{C2} {R2} {ND} {H2} {2 * w} {CS}\n")
    with Pool(NP) as p: list(p.imap_unordered(one, range(-(-w // W)), 1))
    m = np.memmap(O + "-pat0.i1", "i1", "r", shape=(C2, ND, H2)); q = m[::50, ND // 2]; print("horizontal: known", np.mean(q > -128).round(3), "spread by depth", [np.asarray(m[::50, z])[np.asarray(m[::50, z]) > -128].std().round(1) for z in range(ND)]); m = np.memmap(O + "-pat1.i1", "i1", "r", shape=(R2, ND, 2 * w)); print("upright: known", np.mean(m[::5, ND // 2] > -128).round(3), "spread by depth", [np.asarray(m[::5, z])[np.asarray(m[::5, z]) > -128].std().round(1) for z in range(ND)])
