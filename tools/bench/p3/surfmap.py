"""surfmap.py map LAY.npz MARK OUT [Q]: the laid sheet (laysheet.py) as one surface: a grid over the plane, a pixel each Q cells (4): OUT.xyz.f4 (h w 3, cells of 2 voxels, the scroll's frame z y x; nan: nothing), OUT.g.u8 (3 trusted: a patch whose mark is 0 has the most say there; 2 likely; 0 nothing), OUT.two.u8 (255: two places over 8 cells apart want the pixel), OUT.txt (h w u0 v0 Q).
Each patch says where the places round its middle lie: on its own plane, or with its own shape where MARK has K.rel.npy (sheetrelief.py; FLAT=1: not); the most weighty says which, and all within 6 cells of it are blended (weight falling to 0 at 14 cells). MARK: dir with K.mid.npz.
scan OUT RAWDIR L [NP]: OUT.ct.u8: the scan's mean over 5 cells' depth .7 apart along the surface's normal; raw chunks of level L (getraw.py)"""
import sys, os, ctypes, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
from multiprocessing import Pool
from sheetrelief import basis, relief
RAD = 14.; W = 2048; OFF = float(os.environ.get("OFF", 0))   # OFF: the scan read so many cells off the surface
LIB = os.environ.get("LEVVOTE", "bin/levvote.so"); VOTE = ctypes.CDLL(os.path.abspath(LIB)) if os.path.exists(LIB) else None   # levvote.c
VOTE = VOTE if hasattr(VOTE, "blend") else None
def tile(c):
    lo = c * W * Q + O0[0]; i = ORD[np.searchsorted(US, lo - RAD):np.searchsorted(US, lo + W * Q + RAD)]; w = min(W, w_ - c * W)
    if not len(i): return
    k = int(RAD // Q) + 1; pu, pv = (U[i, 0] - lo) / Q, (U[i, 1] - O0[1]) / Q; cu, cv = np.floor(pu).astype(int), np.floor(pv).astype(int); x, e = X[i], E[i]; n = len(i); best = np.zeros(h * w, "f4"); who = np.full(h * w, -1, "i4"); off = [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1)]
    def each():
        for a, b in off:
            qu, qv = cu + a, cv + b; du, dv = (qu + .5 - pu) * Q, (qv + .5 - pv) * Q; t = (np.maximum(1 - (du * du + dv * dv) / RAD ** 2, 0) ** 2 * AR[i]).astype("f4"); j = np.nonzero((qu >= 0) & (qu < w) & (qv >= 0) & (qv < h) & (t > 0))[0]; yield j, qv[j] * w + qu[j], t[j], du[j], dv[j]
    at = lambda j, du, dv: x[j] + e[j, 0] * du[:, None] + e[j, 1] * dv[:, None]
    if REL is not None: rl, nr, B1, B2 = REL[i], NR[i], *basis(NR[i].astype("f4")); d_ = lambda p, q: np.einsum("ij,ij->i", p, q); c1, s1, c2, s2 = d_(e[:, 0], B1), d_(e[:, 1], B1), d_(e[:, 0], B2), d_(e[:, 1], B2); flat = at; at = lambda j, du, dv: flat(j, du, dv) + relief(rl[j], du * c1[j] + dv * s1[j], du * c2[j] + dv * s2[j])[:, None] * nr[j]
    P0 = None if VOTE else np.zeros((h * w, 3), "f4")
    for j, p, t, du, dv in () if VOTE else each():
        o = np.argsort(t, kind="stable"); j, p, t, du, dv = j[o], p[o], t[o], du[o], dv[o]; g = t > best[p]; j, p, t, du, dv = j[g], p[g], t[g], du[g], dv[g]; best[p] = t; m = best[p] == t; j, p, du, dv = j[m], p[m], du[m], dv[m]; who[p] = j; P0[p] = at(j, du, dv)
    S, A, tr, tw = np.zeros((h * w, 3)), np.zeros(h * w), np.zeros(h * w), np.zeros(h * w)
    if VOTE:   # the loops above and below in C
        f = lambda v, t: (lambda v: (keep.append(v), v.ctypes.data_as(ctypes.c_void_p))[1])(np.ascontiguousarray(v, t)); keep = []; y = ctypes.c_int64; assert (AR == 1).all(); z = REL is not None
        VOTE.blend(y(n), f(pu, "f8"), f(pv, "f8"), f(x, "f4"), f(e, "f4"), f(rl, "i1") if z else None, *(f(v, "f4") if z else None for v in ((nr, c1, s1, c2, s2) if z else (0,) * 5)), f(MK[i], "f4"), ctypes.c_double(Q), ctypes.c_int(k), ctypes.c_double(RAD ** 2), y(h), y(w), f(best, "f4"), f(who, "i4"), f(np.zeros(h * w, "i4"), "i4"), f(np.empty((h * w, 3), "f4"), "f4"), f(S, "f8"), f(A, "f8"), f(tr, "f8"), f(tw, "f8"), f(np.empty((n, 7)), "f8"), f(np.zeros(h * w, "i4"), "i4"))
    for j, p, t, du, dv in () if VOTE else each():
        Y = at(j, du, dv); d = np.linalg.norm(Y - P0[p], axis=1); g = d < 6; tw += np.bincount(p[d > 8], t[d > 8], h * w); p, t, Y, j = p[g], t[g], Y[g], j[g]; A += np.bincount(p, t, h * w); tr += np.bincount(p, t * MK[i[j]], h * w)
        for d_ in range(3): S[:, d_] += np.bincount(p, t * Y[:, d_], h * w)
    g = A > .03; s = (slice(None), slice(c * W, c * W + w)); M = np.memmap(OUT + ".xyz.f4", "f4", "r+", shape=(h, w_, 3)); r = np.full((h * w, 3), np.nan, "f4"); r[g] = S[g] / A[g][:, None]; M[s] = r.reshape(h, w, 3); np.memmap(OUT + ".g.u8", "u1", "r+", shape=(h, w_))[s] = np.where(g, np.where(tr > .5 * A, 3, 2), 0).reshape(h, w); np.memmap(OUT + ".two.u8", "u1", "r+", shape=(h, w_))[s] = np.where(g & (tw > .25 * A), 255, 0).reshape(h, w)
def shade(c):
    a, b = max(c * W - 2, 0), min((c + 1) * W + 2, w_); P = np.array(np.memmap(OUT + ".xyz.f4", "f4", "r", shape=(h, w_, 3))[:, a:b]); du = np.full_like(P, np.nan); dv = du.copy(); du[:, 1:-1] = P[:, 2:] - P[:, :-2]; dv[1:-1] = P[2:] - P[:-2]
    for d, ax in ((du, 1), (dv, 0)):   # at rims: one-sided
        f = np.diff(P, axis=ax) * 2; s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        for s in (s0, s1): m = np.isnan(d[tuple(s)]); d[tuple(s)][m] = f[m]
    n = np.cross(du, dv); l = np.linalg.norm(n, axis=2); g = np.isfinite(l) & (l > 1e-6); 
    if not g.any(): return
    n = n[g] / l[g][:, None]; p = P[g]; v = np.zeros(len(p), "f4"); vox = 2. / (1 << (L - 2)); C = {}
    for s in (-1.4, -.7, 0, .7, 1.4):
        q = np.maximum((p + (s + OFF) * n) * vox, 0).astype("i4"); k = q >> 7; key = (k[:, 0] << 20) + (k[:, 1] << 10) + k[:, 2]; r = q & 127; o = np.argsort(key, kind="stable"); cut = np.nonzero(np.r_[True, np.diff(key[o]) != 0])[0]
        for a_, b_ in zip(cut, np.r_[cut[1:], len(o)]):
            i = o[a_:b_]; u = int(key[i[0]])
            if u not in C:
                if len(C) > 400: C.pop(next(iter(C)))
                f = f"{RAW}/{u >> 20}_{u >> 10 & 1023}_{u & 1023}"; C[u] = np.fromfile(f, "u1").reshape(128, 128, 128) if os.path.exists(f) and os.path.getsize(f) == 1 << 21 else None
            if C[u] is not None: v[i] += C[u][r[i, 0], r[i, 1], r[i, 2]] / 5
    I = np.zeros(g.shape, "u1"); I[g] = np.clip(np.rint(v), 1, 255); np.memmap(OUT + ".ct.u8", "u1", "r+", shape=(h, w_))[:, c * W:min((c + 1) * W, w_)] = I[:, c * W - a:min((c + 1) * W, w_) - a]
def size(): t = open(OUT + ".txt").read().split(); return int(t[0]), int(t[1]), np.array([float(t[2]), float(t[3])]), float(t[4])
if AV[1:2] == ["map"]:
    Z = dict(np.load(AV[2])); OUT = AV[4]
    if "leaf" in Z: g = Z["leaf"] == 0; Z.update({k: Z[k][g] for k in ("U", "E", "x", "node", "n")})   # leaves.py: the main sheet alone
    Q = float(AV[5]) if len(AV) > 5 else 4.; U, E, X = Z["U"].astype("f8"), Z["E"], Z["x"]; ORD = np.argsort(U[:, 0]); US = U[ORD, 0]; lim = np.quantile(U[:, 1], [.0005, .9995]) + [-60, 60]; O0 = np.floor(np.array([US[0], max(lim[0], U[:, 1].min())]) / Q) * Q - 2 * Q; h = int((min(lim[1], U[:, 1].max()) - O0[1]) / Q) + 4; w_ = int((US[-1] - O0[0]) / Q) + 4
    if "GRID" in os.environ: h, w_, O0, Q = (lambda t: (int(t[0]), int(t[1]), np.array([float(t[2]), float(t[3])]), float(t[4])))(open(os.environ["GRID"]).read().split())   # the pixels of an earlier map, OLD.txt
    mk = np.concatenate([np.load(f"{AV[3]}/{k}.mid.npz")["mark"] for k in Z["slabs"]]); MK = (mk[Z["node"]] <= 1e-9).astype("f4"); AR = np.ones(len(U), "f4"); REL = NR = None
    if all(os.path.exists(f"{AV[3]}/{k}.rel.npy") for k in Z["slabs"]) and "FLAT" not in os.environ: REL = np.concatenate([(lambda q: np.concatenate([q, np.zeros((int(Z["at"][i + 1] - Z["at"][i]) - len(q), 4, 4), "i1")]))(np.load(f"{AV[3]}/{k}.rel.npy")) for i, k in enumerate(Z["slabs"])])[Z["node"]]; NR = Z["n"]; print("with the patches' own shapes")
    for e, t, s in (("xyz.f4", "f4", (h, w_, 3)), ("g.u8", "u1", (h, w_)), ("two.u8", "u1", (h, w_))): m = np.memmap(f"{OUT}.{e}", t, "w+", shape=s); m[:] = np.nan if t == "f4" else 0; m.flush(); del m
    open(OUT + ".txt", "w").write(f"{h} {w_} {O0[0]} {O0[1]} {Q}\n")
    with Pool(int(os.environ.get("NP", 24))) as p: list(p.imap_unordered(tile, range(-(-w_ // W)), 1))
    g = np.memmap(OUT + ".g.u8", "u1", "r", shape=(h, w_)); t = np.memmap(OUT + ".two.u8", "u1", "r", shape=(h, w_)); a = (Q * 2 * 9.362e-4) ** 2; print(f"{h} x {w_} pixels of {Q * 2 * 9.362e-3:.3f} mm: trusted {(g == 3).sum() * a:.0f} cm2, likely {(g == 2).sum() * a:.0f}, nothing {(g == 0).sum() * a:.0f}; two places want one pixel: {(t > 0).sum() * a:.0f}", flush=True)
if AV[1:2] == ["scan"]:
    OUT, RAW, L = AV[2], AV[3], int(AV[4]); h, w_, O0, Q = size(); m = np.memmap(OUT + ".ct.u8", "u1", "w+", shape=(h, w_)); m.flush(); del m
    with Pool(int(AV[5]) if len(AV) > 5 else 24) as p: list(p.imap_unordered(shade, range(-(-w_ // W)), 1))
