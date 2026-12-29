# hop.py JDIR SCANDIR OUT.npz sound M [SEED] | region PER REG..    does the laid stack go on on its own sheets across a place, or a whole sheet off?
# On either side of the place the scan is averaged along the fibres (1 mm); what is left is a cut through the stack, each fibre a dot at its depth. The two cuts are laid over one another, the one moved by s turns: a stack that goes on fits at s = 0, a hop at +-1
import sys, os
__file__ = os.path.abspath(__file__); src = open(os.path.dirname(__file__) + "/take.py").read(); exec(src[:src.index("def shape(")]); K = 4; NQ = 12; SH = np.tan(np.radians((-6, -3, 0, 3, 6))); BANDS = ((8, 60),); PXU = np.arange(-HW, HW) + .5
def stack(D, N_, j, io, tr):   # the turns' patches round a place, its frame
    ce = D["c"][j]; i = io[tr.query_ball_point(ce, 260)]; N = N_[i] - N_[j]; c = D["c"][i]; own = c[N == 0]; near = own[np.linalg.norm(own - ce, axis=1) < 150]
    if len(near) < 15: return None
    o = near.mean(0); n = np.linalg.svd(near - o, full_matrices=False)[2][2]; up = c[N == 1]; dn = c[N == -1]; sg = (((up - o) @ n).mean() if len(up) else 0) - (((dn - o) @ n).mean() if len(dn) else 0); n = n if sg >= 0 else -n; v = np.array([1., 0, 0]) - n * n[0]
    if np.linalg.norm(v) < .5: return None
    v /= np.linalg.norm(v); u = np.cross(n, v); return dict(at=ce, u=u, v=v, n=n, C=[np.stack([(c[N == m] - ce) @ x for x in (u, v, n)], 1) for m in range(-K, K + 1)])
def heights(P, ax, side):   # the turns' heights from the patches of one side only, on the grid; ax 1: across the height, 0: along the winding
    H = []
    for c in P["C"]: c = c[(c[:, ax] * side > -6) & (abs(c[:, 1 - ax]) < 200) & (abs(c[:, ax]) < 170)]; H.append(surface(c[:, :2], c[:, 2]) if len(c) >= 8 else np.full((len(GR),) * 2, np.nan))
    return H
def cut(P, H, ax, side, band, C):   # dots: [shear][points across, depths], weight
    pa = np.arange(band[0], band[1], 2.) * side; A_, B_ = np.meshgrid(pa, PXU, indexing="ij"); U_, V_ = (B_, A_) if ax == 1 else (A_, B_); gi = [(V_.ravel() - GR[0]) / 8, (U_.ravel() - GR[0]) / 8]; fz = []
    for h in H: b = np.isnan(h); fz.append((nd.map_coordinates(np.where(b, 0, h), gi, order=1, mode="nearest"), nd.map_coordinates(b.astype(float), gi, order=1, mode="nearest") < 1e-6))
    p0 = np.ascontiguousarray(P["at"] + U_.ravel()[:, None] * P["u"] + V_.ravel()[:, None] * P["v"]); f = (np.arange(NQ) + .5) / NQ; out = np.zeros((2 * K * NQ, len(pa), len(PXU)), "f4"); W = np.zeros((2 * K, len(pa), len(PXU)), "u1"); v = ctypes.c_void_p; ptr = lambda z: z.ctypes.data_as(v); nn = P["n"].astype(float)
    for m in range(2 * K):
        (h0, a), (h1, b) = fz[m], fz[m + 1]; g = h1 - h0; k = a & b & (g > 4) & (g < 45)
        if k.mean() < .2: continue
        ends = np.stack([p0[k] + P["n"] * h[k][:, None] for h in (h0, h1)]); lo = np.floor(ends.min((0, 1))).astype(int) - 1; hi = np.ceil(ends.max((0, 1))).astype(int) + 2; B = np.zeros(hi - lo, "u1")
        for c in np.ndindex(*((hi - 1) // 128 - lo // 128 + 1)):
            c = np.array(c) + lo // 128; q = C.get(tuple(int(i) for i in c))
            if q is not None: s, e = np.maximum(c * 128, lo), np.minimum(c * 128 + 128, hi); B[tuple(slice(*i) for i in zip(s - lo, e - lo))] = q[tuple(slice(*i) for i in zip(s - c * 128, e - c * 128))]
        A = np.zeros((NQ, k.size), "f4"); sh = np.array(B.shape, "i8"); lo_ = lo.astype(float); mm = k.astype("u1"); hh, gg = h0.astype(float).copy(), g.astype(float).copy(); hh[~k] = 0; gg[~k] = 0; L.samp(ptr(B), ptr(sh), ptr(lo_), ptr(p0), ptr(nn), ptr(hh), ptr(gg), ptr(mm), ctypes.c_int64(k.size), ptr(f), ctypes.c_int64(NQ), ptr(A)); out[m * NQ:(m + 1) * NQ] = A.reshape(NQ, len(pa), -1); W[m] = k.reshape(len(pa), -1)
    R = []
    for t in SH:   # along fibres that lean by t
        ix = np.clip(np.rint(np.arange(len(PXU)) + t * pa[:, None]).astype(int), 0, len(PXU) - 1); a = np.take_along_axis(out, np.broadcast_to(ix, out.shape), 2).sum(1); w = np.take_along_axis(W, np.broadcast_to(ix, W.shape), 2).sum(1).astype("f4"); w = np.repeat(w, NQ, 0); ok = w > .5 * len(pa); a = np.where(ok, a / np.maximum(w, 1), 0); m = ok.astype("f4"); s = nd.gaussian_filter1d(a, 10, axis=1) / np.maximum(nd.gaussian_filter1d(m, 10, axis=1), .05); R.append(((nd.gaussian_filter1d((a - s) * m, .8, axis=1)) * m, m))
    return R
SS = np.arange(-24, 25); DU = np.arange(-8, 9, 2)   # moves by twelfths of a turn; and along the cut
def match(Ls, Rs):   # likeness for each move, at the lean where both cuts are clearest
    t = int(np.argmax([(l[0] ** 2).sum() / max(l[1].sum(), 1) + (r[0] ** 2).sum() / max(r[1].sum(), 1) for l, r in zip(Ls, Rs)])); (a, ma), (b, mb) = Ls[t], Rs[t]; o = np.zeros((len(SS), len(DU)), "f4"); n = np.zeros(len(SS), "f4"); q, w = a.shape
    for i, s in enumerate(SS):
        x0, x1 = max(0, -s), min(q, q - s)
        for j, d in enumerate(DU):
            y0, y1 = max(0, -d), min(w, w - d); A, MA, B, MB = a[x0:x1, y0:y1], ma[x0:x1, y0:y1], b[x0 + s:x1 + s, y0 + d:y1 + d], mb[x0 + s:x1 + s, y0 + d:y1 + d]; m = MA * MB; o[i, j] = (A * B).sum() / max(np.sqrt((A * A * m).sum() * (B * B * m).sum()), 1e-6); n[i] = m.sum()
    return o, n, SH[t]
def run(P, C):
    out = {}
    for ax in (1, 0):
        H = {s: heights(P, ax, s) for s in (-1, 1)}
        for b, band in enumerate(BANDS): o, n, t = match(cut(P, H[-1], ax, -1, band, C), cut(P, H[1], ax, 1, band, C)); out[ax, b] = (o, n, t)
    return out
def one(i): return run(BOX[0][i], BOX[1])
def wants(P):
    a = np.concatenate([c for c in P["C"] if len(c)]); a = a[(abs(a[:, :2]) < 165).all(1)]; r = P["at"] + a[:, :1] * P["u"] + a[:, 1:2] * P["v"] + a[:, 2:] * P["n"]; r = np.concatenate([r + o for o in np.array(np.meshgrid((-20, 20), (-20, 20), (-20, 20))).reshape(3, -1).T]); return {tuple(int(i) for i in c) for c in np.unique(np.floor(r).astype(int) // 128, axis=0)}
if __name__ == "__main__":
    todo = []; per = int(sys.argv[5])
    if mode == "sound":
        rng = np.random.default_rng(int((sys.argv[6:] + [1])[0])); ks = sorted(int(f.split(".")[0]) for f in os.listdir(J) if f.endswith(".tar.zst")); per = -(-per // (len(ks) - 1))
        for s in ks[:-1]:
            D = load(s); io = np.flatnonzero(D["ok"]); tr = cKDTree(D["c"][io]); bad = D["ok"] & (D["d"] != 0); tb = cKDTree(D["c"][bad]) if bad.any() else None; good = np.flatnonzero(D["ok"] & (D["d"] == 0) & (D["ar"] > 0)); pk = rng.choice(good, 60 * per, False, D["ar"][good] / D["ar"][good].sum()); br = np.flatnonzero(D["N1"][D["b"]] - D["N1"][D["a"]] != D["k"]); tk = cKDTree(D["c"][D["a"][br]]); n = 0
            for j in pk[(tb.query(D["c"][pk])[0] > 230) if tb is not None else slice(None)]:
                if n >= per: break
                P = stack(D, D["N1"], j, io, tr)
                if P is not None: P["meta"] = (s, -1, D["N1"][j], len(tk.query_ball_point(D["c"][j], 150)), 0, 0); todo.append(P); n += 1
    else:
        rng = np.random.default_rng(21); want = {}; [want.setdefault(int(r.split(":")[0]), []).append(int(r.split(":")[1])) for r in sys.argv[6:]]
        for s in sorted(want):
            D = load(s); R, area, dr, par = regions(D); br = np.flatnonzero((D["N1"][D["b"]] - D["N1"][D["a"]] != D["k"]) | (D["N2"][D["b"]] - D["N2"][D["a"]] != D["k"])); tk = cKDTree(D["c"][D["a"][br]]); io = np.flatnonzero(D["ok"]); tr = cKDTree(D["c"][io])
            for r in want[s]:
                m = np.flatnonzero((R == r) & D["ok"] & (D["ar"] > 0)); rest = np.flatnonzero((D["d"] == 0) & D["ok"] & (D["ar"] > 0)); dd = cKDTree(D["c"][m]).query(D["c"][rest], distance_upper_bound=300)[0]; rest = rest[np.isfinite(dd)]
                for grp, q, M in ((1, m, per), (0, rest, per // 2)):
                    q = rng.permutation(q); _, i = np.unique(np.floor(D["c"][q] / 220).astype(int), axis=0, return_index=True); n = 0
                    for j in q[rng.permutation(i)]:
                        if n >= M: break
                        P = stack(D, D["N1"], j, io, tr)
                        if P is not None: P["meta"] = (s, r, D["N1"][j], len(tk.query_ball_point(D["c"][j], 120)), grp, D["N2"][j]); todo.append(P); n += 1
                    print("slabs", s, "region", r, "inside" if grp else "beside", len(i), "squares,", n, "places", flush=True)
    todo.sort(key=lambda P: P["at"][0]); print(len(todo), "places", flush=True); res = []; import multiprocessing as mp; BOX = [None, None]
    with ThreadPoolExecutor(8) as ex:
        for t in range(0, len(todo), 48):
            T_ = todo[t:t + 48]; need = {}; [need.setdefault(c[0], set()).add(c[1:]) for P in T_ for c in wants(P) if min(c) >= 0]; C = {}
            for z, yx in need.items(): C.update({tuple(int(i) for i in k): v.reshape(128, 128, 128) for k, v in SC.layer(z, yx, ex).items()})
            BOX[:] = [T_, C]
            with mp.get_context("fork").Pool(NT) as pool: res += pool.map(one, range(len(T_)), 1)
            print(f"{t + len(T_)} {SC.got / 1e9:.2f} GB", flush=True) if t % 96 == 0 else 0
    np.savez(OUT, like=np.array([[[r[a, b][0] for b in range(len(BANDS))] for a in (1, 0)] for r in res]), n=np.array([[[r[a, b][1] for b in range(len(BANDS))] for a in (1, 0)] for r in res]), lean=np.array([[[r[a, b][2] for b in range(len(BANDS))] for a in (1, 0)] for r in res]), meta=np.array([P["meta"] for P in todo], "f8"), at=np.array([P["at"] for P in todo]), s=SS / NQ, du=DU); print("HOPDONE", f"{SC.got / 1e9:.2f} GB", flush=True)
