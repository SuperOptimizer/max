"""stepct.py MAP LAY.npz WALLS.npz OWN.n UMB RAWDIR OUT [MESH.n] [NP 16]: does the papyrus run on where the strip has a wall? Read in the CT alone (docs/wsm.md, "A step seen in the CT": NOT TAKEN, right less often than "as laid" everywhere)
At each wall place of wallvote.py (OUT-walls.npz) the strip's own section: 3 mm to both sides of the wall, along the strip or up it, averaged over .6 mm across, 16 cells to both sides of the surface (chunks of level 3). climb.py's tracer follows the papyrus over the wall, there and back. Off by under 2.5 cells and both ways alike to 2 cells: the strip is right there (0). 4.5 to 9.5 cells: the sheet goes on a turn up or down (+1, -1). Else it cannot be told (9).
(this judge is at fault, see wallsheet.py) MESH.n (meshcheck.py): the numbers published sheets ask for: where both sides of a wall lie on one sheet, that is the truth to judge by. Prints that, and how it agrees with the fibres' log odds; OUT-stepct.npz: n, d1, d2 for each row of WALLS"""
import sys, os, numpy as np
AV = sys.argv; MP, LAY, WL, OWN, UMB, RAW, OUT = AV[1:8]; MESH = AV[8] if len(AV) > 8 and AV[8] != "-" else None; NP = int(AV[9]) if len(AV) > 9 else 16
from multiprocessing import Pool
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, map_coordinates
h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(MP + ".txt").read().split())]; X = np.memmap(MP + ".xyz.f4", "f4", "r", shape=(h, w, 3)); R = np.load(WL)["R"]; UB = np.loadtxt(UMB); L, BW, DM = 40, 4, 16.; DS = np.arange(-DM, DM + .1, .5); NS = 97; W = int(os.environ.get("W", 11)); SM = int(os.environ.get("SM", 15))   # pixels to both sides, pixels across, cells of depth; half cells
def raw(p, C):   # cells -> CT, chunks of 128
    q = np.rint(p).astype("i8"); q = np.maximum(q, 0); k = q >> 7; key = (k @ np.array([1 << 20, 1 << 10, 1])); o = np.zeros(key.shape, "u1"); u, inv = np.unique(key, return_inverse=True); inv = inv.reshape(key.shape); r = q & 127
    for i, c in enumerate(u.tolist()):
        if c not in C:
            if len(C) > 200: C.pop(next(iter(C)))
            f = f"{RAW}/{c >> 20}_{c >> 10 & 1023}_{c & 1023}"; C[c] = np.memmap(f, "u1", "r", shape=(128, 128, 128)) if os.path.exists(f) and os.path.getsize(f) == 1 << 21 else None
        if C[c] is not None: m = inv == i; a = r[m]; o[m] = C[c][a[:, 0], a[:, 1], a[:, 2]]
    return o
def trace(S, d):   # as climb.py's, from depth d (half cells) on
    q = np.arange(-4, 4.1, .5); wv = np.arange(-W, W + 1); look = lambda i, z: np.interp(z + wv + len(DS) // 2, np.arange(len(DS)), S[i])
    def nrm(v): v = v - v.mean(); return v / max(np.linalg.norm(v), 1e-6)
    M = [nrm(look(0, d))]; zz = (q[:, None] + wv[None] + len(DS) // 2)
    for i in range(1, len(S)): t = nrm(np.mean(M[-8:], 0)); V = np.interp(d + zz, np.arange(len(DS)), S[i]); V = V - V.mean(1, keepdims=True); V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6); s = V @ t - .01 * abs(q); d = float(np.clip(d + q[s.argmax()], -(len(DS) // 2) + W + 1, len(DS) // 2 - W - 1)); M.append(nrm(look(i, d)))
    return d
def one(js):
    C = {}; out = []
    for j in js:
        u, v, ax = int(R[j, 17]), int(R[j, 18]), int(R[j, 4]); a, b = (slice(v - BW - 6, v + BW + 7), slice(u - L - 6, u + L + 7)) if ax == 0 else (slice(v - L - 6, v + L + 7), slice(u - BW - 6, u + BW + 7))
        if a.start < 0 or b.start < 0 or a.stop > h or b.stop > w: out.append((np.nan, np.nan, 0)); continue
        P = np.asarray(X[a, b]).astype("f8"); P = P if ax == 0 else P.transpose(1, 0, 2)   # across x along
        if not np.isfinite(P).all():
            g = np.isfinite(P[..., 0])
            if g.mean() < .8: out.append((np.nan, np.nan, 0)); continue
            for r in range(len(P)):
                if g[r].sum() > 40:
                    for t in range(3): P[r, :, t] = np.interp(np.arange(P.shape[1]), np.nonzero(g[r])[0], P[r, g[r], t])
            if not np.isfinite(P).all(): out.append((np.nan, np.nan, 0)); continue
        s = uniform_filter1d(uniform_filter1d(uniform_filter1d(P, SM, 1, mode="nearest"), SM, 1, mode="nearest"), 7, 0); n = np.cross(np.gradient(s, axis=1), np.gradient(s, axis=0)); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); P, s, n = P[6:-6, 6:-6], s[6:-6, 6:-6], n[6:-6, 6:-6]; of = ((P - s) * n).sum(2) * 2; ol, or_ = np.median(of[:, :6]), np.median(of[:, -6:]); P = s; e = np.linspace(0, 2 * L, NS); i = np.minimum(e.astype(int), 2 * L - 1); f = (e - i)[None, :, None]; p = P[:, i] * (1 - f) + P[:, i + 1] * f; m = n[:, i] * (1 - f) + n[:, i + 1] * f; c = p[len(p) // 2, NS // 2]; r = c[1:] - np.array([np.interp(c[0], UB[:, 0], UB[:, t]) for t in (1, 2)]) * UBS; up = np.sign(m[len(p) // 2, NS // 2, 1:] @ r)
        S = gaussian_filter1d(raw(p[:, :, None] + m[:, :, None] * DS[None, None, :, None], C).astype("f4").mean(0), 1., axis=0); out.append(((trace(S, ol) - or_) / 2 * up, (trace(S[::-1], or_) - ol) / 2 * up, 1))
    return np.array(out)
UBS = .5 if np.median(UB[:, 1]) > .75 * np.nanmedian(X[h // 2, ::997, 1]) * 1.6 else 1.   # the centre line is in voxels of 9.36 um, the strip in cells of two
if __name__ == "__main__":
    print("centre line's scale", UBS); o = np.lexsort((R[:, 18] // 64, R[:, 17] // 512)); J = [o[i:i + 60] for i in range(0, len(o), 60)]
    with Pool(NP) as p: r = np.concatenate(p.map(one, J, 1))
    D = np.zeros((len(R), 3)); D[o] = r; z = np.load(LAY); own = np.fromfile(OWN, "i4"); K = np.full((len(own), 2), np.nan, "f4"); K[z["node"]] = z["U"]; a, b = R[:, 10].astype("i8"), R[:, 11].astype("i8"); sd = np.sign(np.where(R[:, 4] == 0, K[b, 0] - K[a, 0], K[b, 1] - K[a, 1]))   # from the outer patch a to the inner one b: along the axis or against it
    d1, d2 = np.where(sd > 0, D[:, 0], D[:, 1]), np.where(sd > 0, D[:, 1], D[:, 0]); d = (d1 - d2) / 2; ok = (D[:, 2] > 0) & np.isfinite(sd) & (sd != 0) & (abs(d1 + d2) < 2); n = np.where(ok & (abs(d) < 2.5), 0, np.where(ok & (abs(d) >= 4.5) & (abs(d) <= 9.5), np.sign(d), 9)).astype(int); np.savez_compressed(OUT + "-stepct.npz", n=n, d1=d1, d2=d2); dl = R[:, 13].astype(int); sp = n != 9
    print(f"{len(R)} wall places, read {D[:, 2].mean():.3f}, both ways alike {ok.mean():.3f}, speaks {sp.mean():.3f}: as laid {np.mean(n[sp] == 0):.3f}, as the other solve asks {np.mean(n[sp] == dl[sp]):.3f}, the other way {np.mean(n[sp] == -dl[sp]):.3f}")
    if MESH:
        M = np.fromfile(MESH, "i4"); g = (M[a] > -2 ** 31) & (M[b] > -2 ** 31); t = np.where(g, (M[b].astype("i8") - M[a]) - (own[b] - own[a]), 99); g &= abs(t) <= 1; q = g & sp; print(f"{len(R)}: both sides on one published sheet: {g.sum()} places, truth as laid {np.mean(t[g] == 0):.3f}; speaks on {q.sum() / max(g.sum(), 1):.3f}")
        for v in (0, 1, -1): k = q & (t == v); print(f"   truth {v:+d}: {k.sum()}; read 0 {np.mean(n[k] == 0):.3f}, +1 {np.mean(n[k] == -1):.3f}, -1 {np.mean(n[k] == 1):.3f}")   # a patch that ought to have a number more has the sheet a turn below it
        print(f"   right {np.mean(n[q] == -t[q]):.3f} of {q.sum()}; as laid or not: right {np.mean((n[q] == 0) == (t[q] == 0)):.3f}")
    lo = R[:, 2]
    for v, s in ((0, "as laid"), (1, "as asked")): k = sp & (n == 0 if v == 0 else n == dl); print(f"   where the CT says {s}: {k.sum()} places, the fibres' mean log odds for what is laid {lo[k].mean():+.3f}")
