"""levels.py OUT LAY.npz MARK UMB [ROUNDS] [NP]: bridged ground (bridge.py) set in order among the sheets it passes, so that the surface does not run through itself. The turn count as a field: every patch says it for the points of a grid (4 cells) near it: its own count, on by the depth over the sheets' distance there (MARK/K.rel.npy, K.spc.npy: sheetrelief.py); weighted mean; where no patch speaks the field is filled smoothly from the sides (harmonic); outside the outermost sheet and within the innermost it goes on by a turn each 7 cells. It has one value at each place, so sheets laid where it is whole cannot cross. Each bridged point, and each known one over .2 turns off (there two patches with one number lie on two sheets), is moved along the field's slope to its own count and spread evenly between its neighbours there, ROUNDS (8) times, at every second pixel; the other points stay. Changes OUT.xyz.f4; known ground that was moved is at most likely in OUT.g.u8. OUT.sup.u8: 1 for bridged pixels whose count there comes from a patch near by, carried on (not: a patch lies there; gapkind.py tells that). The field stays in /dev/shm/lev-(working folder)-(OUT).f4 while it runs (until 29 December 2026 without the folder's name: of two layings at once on one machine one wrote into the other's field, PHerc0483A and 0483B): 4 GB for three slabs, 15 for the whole scroll"""
import sys, os, ctypes, numpy as np
AV = sys.argv; O, LAY, MARK, UM = AV[1:5]; RN = int(AV[5]) if len(AV) > 5 else 8; NP = int(AV[6]) if len(AV) > 6 else 16; sys.argv = [AV[0], O, LAY]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bridge as B
from layfast import FAST, I8, Ptr, at_, together
from sheetrelief import basis, relief
from multiprocessing import Pool
from scipy.ndimage import binary_dilation, label, find_objects, map_coordinates
from scipy.sparse import csr_matrix, diags
h, w, u0, v0, Q = B.h, B.w, B.u0, B.v0, B.Q; D, S, ZS, MG = 2, 4, 96, 48; HOLD = float(os.environ.get("HOLDW", 10)); SHM = "/dev/shm/lev-" + os.path.basename(os.getcwd()) + "-" + O.replace("/", "_") + ".f4"; U_ = np.loadtxt(UM)
LIB = os.environ.get("LEVVOTE", "bin/levvote.so"); VOTE = ctypes.CDLL(os.path.abspath(LIB)) if os.path.exists(LIB) else None
def angle(P): v = P[:, 0] * 2.; return SG * np.arctan2(P[:, 1] * 2 - np.interp(v, U_[:, 0], U_[:, 1]), P[:, 2] * 2 - np.interp(v, U_[:, 0], U_[:, 2])).astype("f4") / (2 * np.pi)
def fill3(F, K, it):   # harmonic, coarse to fine
    if min(F.shape) > 7 and not K.all():
        s = [n + n % 2 for n in F.shape]; p = [(0, a - b) for a, b in zip(s, F.shape)]; k = np.pad(K, p).reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2); n = k.sum((1, 3, 5), dtype="f4"); f = (np.pad(np.where(K, F, 0), p).reshape(k.shape)).sum((1, 3, 5), dtype="f4") / np.maximum(n, 1); c = fill3(f, n > 0, it); c = np.repeat(np.repeat(np.repeat(c, 2, 0), 2, 1), 2, 2)[:F.shape[0], :F.shape[1], :F.shape[2]]; F = np.where(K, F, c)
    elif not K.all(): F = np.where(K, F, F[K].mean() if K.any() else 0)
    if hasattr(VOTE, "smooth") and K.any() and not K.all(): n, a, b = F.shape; P = np.pad(F.astype("f4"), 1, "edge"); VOTE.smooth(*map(I8, F.shape), at_(np.ascontiguousarray(K)), it, *map(at_, (P, np.empty((a, b), "f4"), np.empty((a, b), "f4")))); return P[1:-1, 1:-1, 1:-1].copy()
    u = np.nonzero(~K.ravel())[0]
    if not len(u) or not K.any(): return F.astype("f4")
    if len(u) > .2 * K.size:   # most of it free: whole planes in place, the one before kept as it was; else only the free points: the same sums
        n, a, b = F.shape; P = np.pad(F.astype("f4"), 1, "edge"); t = np.empty((a, b), "f4"); free = ~K
        for _ in range(it):
            was = P[0, 1:-1, 1:-1].copy()
            for z in range(1, n + 1): q = P[z]; np.add(was, P[z + 1, 1:-1, 1:-1], out=t); was = q[1:-1, 1:-1].copy(); t += q[:-2, 1:-1]; t += q[2:, 1:-1]; t += q[1:-1, :-2]; t += q[1:-1, 2:]; t /= 6; np.copyto(q[1:-1, 1:-1], t, where=free[z - 1])
            P[0] = P[1]; P[-1] = P[-2]; P[:, 0] = P[:, 1]; P[:, -1] = P[:, -2]; P[:, :, 0] = P[:, :, 1]; P[:, :, -1] = P[:, :, -2]
        return P[1:-1, 1:-1, 1:-1].copy()
    a, b = F.shape[1:]; f = F.astype("f4").ravel(); z, y, x = u // (a * b), u // b % a, u % b; nb = [np.where(z > 0, u - a * b, u), np.where(z < F.shape[0] - 1, u + a * b, u), np.where(y > 0, u - b, u), np.where(y < a - 1, u + b, u), np.where(x > 0, u - 1, u), np.where(x < b - 1, u + 1, u)]
    for _ in range(it):
        s = f[nb[0]]
        for q in nb[1:]: s += f[q]
        f[u] = s / 6
    return f.reshape(F.shape)
def ends(F, K, a):   # outside the outermost known sheet, and within the innermost, the count goes on by a turn each 7 cells: 1 degree wide sectors, 32 cells high
    y, x = (np.arange(OY, OY + NY) * S)[:, None] * 2., (np.arange(OX, OX + NX) * S)[None] * 2.
    for k in range(0, len(F), 8):
        z = (a + (k + 4) * S) * 2; dy, dx = y - np.interp(z, U_[:, 0], U_[:, 1]), x - np.interp(z, U_[:, 0], U_[:, 2]); r = np.hypot(dy, dx).astype("f4") / 2; b = np.minimum(((np.arctan2(dy, dx) / np.pi + 1) * 180).astype("i4"), 359); f, m = F[k:k + 8], K[k:k + 8]; i = np.nonzero(m); rr, bb, ff = r[i[1:]], b[i[1:]], f[i]
        if len(rr) < 1000: continue
        for sg in (1, -1):   # out, in
            e = np.full(360, -np.inf); v = sg * rr; VOTE.most(ctypes.c_int64(len(v)), *(o.ctypes.data_as(ctypes.c_void_p) for o in (bb, v, e))) if VOTE and (bb.dtype, v.dtype) == ("i4", "f4") else np.maximum.at(e, bb, v); e = np.where(np.isfinite(e), e, np.nan); q = sg * rr > e[bb] - 6; n = np.bincount(bb[q], minlength=360); t = np.where(n > 0, np.bincount(bb[q], ff[q] - (rr[q] - sg * e[bb[q]]) / 7, 360) / np.maximum(n, 1), np.nan); w3 = lambda v: np.nanmedian(np.stack([np.roll(v, j) for j in range(-2, 3)]), 0); e, t = w3(e), w3(t); ok = np.isfinite(e); j = np.arange(360)
            if ok.sum() < 90: continue
            e, t = (np.interp(j, np.r_[j[ok] - 360, j[ok], j[ok] + 360], np.tile(v[ok], 3)) for v in (e, t)); o = sg * r > e[b] + 9; f[:, o] = np.where(m[:, o], f[:, o], (t[b] + (r - sg * e[b]) / 7)[o]); m[:, o] = True
def field(z0):   # nodes at z0 .. z0 + ZS
    a, b = z0 - MG, z0 + ZS + MG; m = np.nonzero((PX[:, 0] >= a - 12) & (PX[:, 0] < b + 12))[0]; g = ((b - a) // S, NY, NX); n = g[0] * g[1] * g[2]; A, V = np.zeros(n, "f4"), np.zeros(n, "f4"); r = np.arange(-3, 4)
    if VOTE and len(m):   # levvote.c: the loop below
        AN = np.empty(g, "f4"); P = np.empty((NY * NX, 3)); P[:, 1] = np.repeat(np.arange(OY, OY + NY), NX) * float(S); P[:, 2] = np.tile(np.arange(OX, OX + NX), NY) * float(S)
        for k in range(g[0]): P[:, 0] = (a // S + k) * float(S); AN[k] = angle(P).reshape(NY, NX)
        x, nr = np.ascontiguousarray(PX[m]), np.ascontiguousarray(PN[m]); e1, e2 = (np.ascontiguousarray(v) for v in basis(nr)); q = [x, nr, e1, e2, np.ascontiguousarray(SPC[m]), PT[m].astype("f8"), angle(x), np.ascontiguousarray(REL[m])]; assert [str(v.dtype) for v in q] == ["float32"] * 5 + ["float64", "float32", "int8"], [v.dtype for v in q]
        y = ctypes.c_int64; f = lambda v: v.ctypes.data_as(ctypes.c_void_p); VOTE.vote(y(len(m)), *map(f, q), ctypes.c_int(S), *map(y, (*g, a // S, OY, OX)), f(AN), f(A), f(V)); del AN, P, x, nr, e1, e2, q
    for lo in range(0, 0 if VOTE else len(m), 20000):
        i = m[lo:lo + 20000]; x, nr, sp, t = PX[i], PN[i], SPC[i], PT[i]; e1, e2 = basis(nr); th = angle(x); q0 = np.floor(x / S + .5).astype("i4")
        for dz in r:
            for dy in r:
                for dx in r:
                    q = q0 + (dz, dy, dx); d = (q * S - x).astype("f4"); s = (d * nr).sum(1); l2 = (d * d).sum(1) - s * s; j = np.nonzero((l2 < 121) & (abs(s) < .75 * sp + 1))[0]
                    if not len(j): continue
                    P = q[j]; ok = (P[:, 0] * S >= a) & (P[:, 0] * S < b) & (P[:, 1] >= OY) & (P[:, 1] < OY + NY) & (P[:, 2] >= OX) & (P[:, 2] < OX + NX); j, P = j[ok], P[ok]
                    if not len(j): continue
                    s = s[j] - relief(REL[i[j]], (d[j] * e1[j]).sum(1), (d[j] * e2[j]).sum(1)); at = (P[:, 0] - a // S) * (NY * NX) + (P[:, 1] - OY) * NX + P[:, 2] - OX; f = s / sp[j]; wt = (1 - l2[j] / 121) ** 2 * np.maximum(1 - 1.2 * abs(f), .01); dt = angle(P * float(S)) - th[j]; dt -= np.rint(dt); v = t[j] + f - dt; np.add.at(A, at, wt); np.add.at(V, at, wt * v)
    K = A > .02; F = np.where(K, V / np.maximum(A, 1e-6), 0).reshape(g); K = K.reshape(g); kn = K.mean(); K0 = K.copy(); ends(F, K, a); F = fill3(F, K, 24); c = MG // S; M = np.memmap(SHM, "f4", "r+", shape=(NZ, NY, NX)); k0 = (z0 - OZ) // S; M[k0:k0 + ZS // S] = F[c:c + ZS // S][:max(NZ - k0, 0)]; np.memmap(SHM + "k", "u1", "r+", shape=(NZ, NY, NX))[k0:k0 + ZS // S] = K0[c:c + ZS // S][:max(NZ - k0, 0)]; return kn
def look(c):   # a stretch of points: how far off their count, and the step that would mend it
    P = X.reshape(-1, 3)[IX[c:c + 400000]]; M = np.memmap(SHM, "f4", "r", shape=(NZ, NY, NX)); q = P / S - (OZ // S, OY, OX); i = np.floor(q).astype("i4"); f = (q - i).astype("f4"); i = np.clip(i, 0, np.array([NZ, NY, NX]) - 2); v = np.zeros((2, 2, 2, len(P)), "f4")
    for a in (0, 1):
        for b in (0, 1):
            for d in (0, 1): v[a, b, d] = M[i[:, 0] + a, i[:, 1] + b, i[:, 2] + d]
    z, y, x = f.T; vz = v[0] * (1 - z) + v[1] * z; vy = vz[0] * (1 - y) + vz[1] * y; t = vy[0] * (1 - x) + vy[1] * x; gz = v[1] - v[0]; gz = (gz[0, 0] * (1 - y) + gz[1, 0] * y) * (1 - x) + (gz[0, 1] * (1 - y) + gz[1, 1] * y) * x; gy = vz[1] - vz[0]; gy = gy[0] * (1 - x) + gy[1] * x; gx = vy[1] - vy[0]; g = np.stack([gz, gy, gx], 1) / S
    th = angle(P); e = t + th; e -= np.rint(TP_[c:c + 400000] + th); ln = np.maximum(np.linalg.norm(g, axis=1), .04); st = -(e / ln)[:, None] * g / ln[:, None]; n = np.linalg.norm(st, axis=1, keepdims=True); i = IX[c:c + 400000]; EE[c:c + 400000] = abs(e); NM.reshape(-1, 3)[i] = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6); RQ.reshape(-1, 3)[i] = st * np.minimum(1, np.where(abs(e) > 1.5, 80, 8)[:, None] / np.maximum(n, 1e-6))
def solve(a):   # one gap: the points as evenly spread as they can lie (least squares of the steps to the next points, the rims fixed), each held to its level along the field's slope; known ones keep their steps to each other
    s, l = a; un = LB[s] == l; n = un.sum(); N = NM[s][un].astype("f8"); X_ = X[s]; x = X_[un].astype("f8"); iso = np.where(G[s][un] > 1, 2., 0.)[:, None]; hd = np.where(iso > 0, 0, HOLD); t_ = x + RQ[s][un]; tg = (hd * N * t_).sum(1); ix = np.full(un.shape, -1, "i4"); ix[un] = np.arange(n); K = KN[s] & ~un; kn = G[s] > 1; dg = np.zeros(n); b = N * tg[:, None] + iso * t_; pa = []
    for ax in (0, 1):
        p, q = [slice(None)] * 2, [slice(None)] * 2; p[ax], q[ax] = slice(0, -1), slice(1, None); p, q = tuple(p), tuple(q); i, j = ix[p], ix[q]; g = (i >= 0) & (j >= 0); pa.append((i[g], j[g])); dg += np.bincount(i[g], minlength=n) + np.bincount(j[g], minlength=n); o = g & kn[p] & kn[q]; c = X_[p][o] - X_[q][o]   # between known points: the step they have
        for d in range(3): b[:, d] += np.bincount(i[o], c[:, d], n) - np.bincount(j[o], c[:, d], n)
        for u, k, Y, Yu in ((i, K[q], X_[q], X_[p]), (j, K[p], X_[p], X_[q])):
            g = (u >= 0) & k; dg += np.bincount(u[g], minlength=n); y = np.where(kn[p if u is i else q][g][:, None], Yu[g], Y[g])
            for d in range(3): b[:, d] += np.bincount(u[g], y[:, d], n)
    i, j = (np.concatenate(v) for v in zip(*pa)); W = csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (n, n)); dg = (dg + 1e-3)[:, None] + iso; b += 1e-3 * x; A = lambda y: dg * y - W @ y + N * (hd * (N * y).sum(1)[:, None]); pre = lambda v: (v - N * (hd / (dg + hd) * (N * v).sum(1)[:, None])) / dg   # exact for a point by itself
    R = b - A(x); z = pre(R); p = z.copy(); rz = (R * z).sum(); r0 = max(np.sqrt((R * R).sum()), 1e-9)
    for _ in range(400):
        if np.sqrt((R * R).sum()) < 2e-3 * r0: break
        q = A(p); al = rz / max((p * q).sum(), 1e-30); x += al * p; R -= al * q; z = pre(R); r2 = (R * z).sum(); p = z + r2 / max(rz, 1e-30) * p; rz = r2
    return s, l, (x - X_[un]).astype("f4")
def full(a):   # the shifts at the map's own pixels
    b = min(a + 4096, w); M = np.memmap(O + ".xyz.f4", "f4", "r+", shape=(h, w, 3)); G = np.memmap(O + ".g.u8", "u1", "r+", shape=(h, w)); y, x = np.nonzero(np.asarray(G[:, a:b]) > 0); P = np.asarray(M[y, x + a]); q = [y / D, x / D]
    sh = [np.nan_to_num(map_coordinates(SH[..., j][:, a // D:b // D + 2], q, order=1, mode="nearest")) for j in range(3)]
    for j in range(3): P[:, j] += sh[j]
    M[y, x + a] = P; mv = sum(v ** 2 for v in sh) > 4; g = np.asarray(G[y, x + a]); G[y, x + a] = np.where(mv, np.minimum(g, 2), g); q = np.nonzero(g == 1)[0]; i = np.clip(np.rint(P[q] / S).astype("i4") - (OZ // S, OY, OX), 0, np.array([NZ, NY, NX]) - 1); on = np.memmap(SHM + "k", "u1", "r", shape=(NZ, NY, NX))[i[:, 0], i[:, 1], i[:, 2]] > 0; e = ER[:, a // D:b // D + 2]; on &= abs(e[np.minimum(y[q] // D, e.shape[0] - 1), np.minimum(x[q] // D, e.shape[1] - 1)]) < .15; m = np.zeros((h, b - a), "u1"); m[y[q][on], x[q][on]] = 1; np.memmap(O + ".sup.u8", "u1", "r+", shape=(h, w))[:, a:b] = m; return int((mv & (g == 3)).sum()), int((mv & (g == 2)).sum()), int(on.sum()), len(q)
if __name__ == "__main__":
    Z = np.load(LAY); m = Z["leaf"] == 0 if "leaf" in Z else np.ones(len(Z["U"]), bool); PX, PN, PT = Z["x"][m], Z["n"][m], Z["T"][m]; nd = Z["node"][m]; at = Z["at"]; cat = lambda e, z: np.concatenate([(lambda q: np.concatenate([q, np.zeros((int(at[i + 1] - at[i]) - len(q),) + q.shape[1:], q.dtype)]))(np.load(f"{MARK}/{k}.{e}.npy")) for i, k in enumerate(Z["slabs"])])[nd]; REL = cat("rel", 0); SPC = cat("spc", 0) / 8.; SPC = np.where(SPC > 0, np.clip(SPC, 3.5, 16), 7.).astype("f4")
    SG = 1.; q = np.random.default_rng(0).integers(0, len(Z["a"]), 200000); a, b = Z["a"][q], Z["b"][q]; dt = angle(Z["x"][b]) - angle(Z["x"][a]); g = abs(dt) < .2; SG = -np.sign((dt[g] * (Z["T"][b] - Z["T"][a])[g]).sum()); r = Z["T"][a] + angle(Z["x"][a]); print(f"count plus angle is whole within .02 at {np.mean(abs(r - np.rint(r)) < .02):.4f} of the patches", flush=True)
    lo, hi = PX.min(0) - [16, 80, 80], PX.max(0) + [16, 80, 80]; OZ = int(lo[0] // S * S); OY, OX = (int(v // S) for v in lo[1:]); NZ = int(hi[0] - OZ) // S + 1; NY, NX = int(hi[1] // S) - OY + 1, int(hi[2] // S) - OX + 1; np.memmap(SHM, "f4", "w+", shape=(NZ, NY, NX)).flush(); np.memmap(SHM + "k", "u1", "w+", shape=(NZ, NY, NX)).flush()
    with Pool(NP) as p: r = p.map(field, range(OZ, OZ + NZ * S, ZS), 1)
    print(f"field of {NZ} x {NY} x {NX}, by patches {np.mean(r):.3f}", flush=True)
    X = np.array(np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))[::D, ::D]); G = np.array(np.memmap(O + ".g.u8", "u1", "r", shape=(h, w))[::D, ::D]); KN = np.isfinite(X[..., 0]) & (G > 0); hh, ww = -(-h // 8), -(-w // 8); U = Z["U"][m]; i = ((U[:, 1] - v0) / Q / 8).astype(int), ((U[:, 0] - u0) / Q / 8).astype(int); f = (i[0] >= 0) & (i[0] < hh) & (i[1] >= 0) & (i[1] < ww); k = i[0][f] * ww + i[1][f]; c = np.bincount(k, minlength=hh * ww); Tm = B.harmonic((np.bincount(k, PT[f], hh * ww) / np.maximum(c, 1)).reshape(hh, ww, 1).astype("f4"), c.reshape(hh, ww) > 0, np.ones((hh, ww), bool), 60)[..., 0]
    yy, xx = np.nonzero(KN); IX = yy * X.shape[1] + xx; TP_ = map_coordinates(Tm, [(yy * D - 3.5) / 8, (xx * D - 3.5) / 8], order=1, mode="nearest"); gr = G[KN]; SH = np.zeros_like(X); ob = None
    EE = np.memmap(SHM + "e", "f4", "w+", shape=(max(len(IX), 1),)); RQ, NM = (np.memmap(SHM + v, "f4", "w+", shape=X.shape) for v in "rn")   # shared: the children write their stretch
    if FAST:   # laysolve.c: look() and solve() by threads, no children
        C_, tm = np.ascontiguousarray, Ptr(FAST.team(NP)); X, IX, TP_, KN8, DX = C_(X), C_(IX.astype("i8")), C_(TP_.astype("f4")), KN.astype("u1"), np.zeros_like(X); M = np.memmap(SHM, "f4", "r", shape=(NZ, NY, NX)); dims, off = np.array([NZ, NY, NX], "i8"), np.array([OZ // S, OY, OX], "i8"); from multiprocessing.pool import ThreadPool; TP = ThreadPool(NP)
        def looks(): P = X.reshape(-1, 3); th = np.concatenate(TP.map(lambda c: angle(P[IX[c:c + 400000]]), range(0, len(IX), 400000)) or [np.zeros(0, "f4")]); together(tm, NP, FAST.look, I8(len(IX)), *map(at_, (IX, X, M, dims, off)), S, *map(at_, (th, TP_, EE, NM, RQ)))
        def spread(): box = np.array([[o[0].start, min(o[0].stop, X.shape[0]), o[1].start, min(o[1].stop, X.shape[1])] for o, _ in ob], "i8"), np.array([l for _, l in ob], "i4"); together(tm, NP, FAST.gaps, I8(len(ob)), *map(at_, box), I8(X.shape[1]), *map(at_, (LB, X, G, KN8, NM, RQ)), ctypes.c_double(HOLD), at_(DX)); together(tm, NP, FAST.shift, I8(LB.size), *map(at_, (LB, DX, X, SH)))
    for q in range(RN + 1):
        if FAST: looks()
        else:
            with Pool(NP) as p: p.map(look, range(0, len(IX), 400000), 1)
        e = EE
        if q in (0, RN): print(f"round {q}: turns off: " + "; ".join(f"{n} median {np.median(e[gr == v]):.3f}, over .2 {np.mean(e[gr == v] > .2):.4f}, over .4 {np.mean(e[gr == v] > .4):.4f}" for v, n in ((3, "trusted"), (2, "likely"), (1, "bridged")) if (gr == v).any()), flush=True)
        if q == RN: break
        if ob is None: OFF = np.zeros(KN.shape, bool); OFF[KN] = (e > .2) & (gr > 1); OFF = binary_dilation(OFF, iterations=2) & KN & (G > 1); LB, _ = label(OFF | (KN & (G == 1))); ob = find_objects(LB); ob = [(tuple(slice(max(v.start - 1, 0), v.stop + 1) for v in o), l + 1) for l, o in enumerate(ob)]; big = np.array([(o[0].stop - o[0].start) * (o[1].stop - o[1].start) for o, _ in ob]); ob = [ob[i] for i in np.argsort(-big, kind="stable")]; nb = int((big > 20000).sum())   # the large ones first, one by one: none is left over for the end
        if FAST: spread(); continue
        with Pool(NP) as p: T = p.map_async(solve, ob[:nb], 1); T2 = p.map_async(solve, ob[nb:], 64); T = T.get() + T2.get()
        for s, l, x_ in T: u = LB[s] == l; X[s][u] += x_; SH[s][u] += x_
    ER = np.ones(KN.shape, "f4"); ER[KN] = e; np.memmap(O + ".sup.u8", "u1", "w+", shape=(h, w)).flush()
    with Pool(NP) as p: r = np.array(p.map(full, range(0, w, 4096), 1)); a = (Q * 18.724e-4) ** 2; print(f"known ground moved by over 2 cells: trusted {r[:, 0].sum() * a:.1f} cm2, likely {r[:, 1].sum() * a:.1f}; bridged ground whose count comes from a patch near by: {r[:, 2].sum() * a:.0f} of {r[:, 3].sum() * a:.0f} cm2")
    [os.remove(SHM + v) for v in ("", "k", "e", "r", "n")]
