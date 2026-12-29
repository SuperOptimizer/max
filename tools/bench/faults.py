"""faults.py BOX [new|old] [--field v3.npz] [--hop 24] [--n 6000] [--pic OUT.png X]: how far a sheet can be followed before its surface fails: docs/wsm.md, "Unbroken sheets".
From random papyrus on a surface numbered N: a hop along the sheet by the CT's own direction, not the surface's; there the surface N must be met within half the spacing, then the walk is set back on it. Else the walk ends in a fault:
gap: no surface there; jump: another number, and the sheets on both sides changed alike; dislocation: another number, the sheets on the two sides changed unlike (one lost or added). It ends without a fault at the box's side and where the CT itself has no sheet (planarity under .4 or empty): a tear stays a break.
--x X: walks in the cut across x at box voxel X only, for the picture (bandpic.py marks them). Prints faults per cm by kind, the share of papyrus followed 2, 5 and 10 mm one way without a fault (Kaplan-Meier, times the share that has a surface at all), and where the faults sit"""
import sys, numpy as np
A = sys.argv[1:]; D = A[0]; old = "old" in A[1:2]; op = lambda k, d: A[A.index(k) + 1] if k in A else d; HOP = float(op("--hop", 24)); NW = int(op("--n", 6000)); FLD = op("--field", D + "/v3.npz")
B = [int(float(v)) for v in open(D + "/box.txt").read().split()[:6]]; o = np.array(B[::2]); n = np.array(B[1::2]) - o; h = tuple(n // 2); N = np.load(D + "/norm.npy"); ct = np.memmap(D + "/ct.u8", np.uint8, "r", shape=tuple(n)); rng = np.random.default_rng(7); VX = .0096
a, b = ((N[:, c].astype("f4") - 1) / 127 - 1 for c in (0, 1)); nv = np.stack([1 - abs((a + b) / 2) - abs((a - b) / 2), (a + b) / 2, (a - b) / 2]); nv /= np.linalg.norm(nv, axis=0); pl = N[:, 2] / 255.; pap = N[:, 0] > 0
g = lambda k: np.memmap(f"{D}/fit-{k}.u8", np.uint8, "r", shape=h)[2::4, 1::2, 1::2].astype("f4")
t1, t2, t3, t4, t5 = (g(k) / 255 for k in ("t1", "t2", "t3", "t4", "t5")); sp = g("sp"); q = nv[0] ** 2 * (1 - t1 - t2).clip(0, 1) + nv[1] ** 2 * t1 + nv[2] ** 2 * t2 + 2 * (nv[0] * nv[1] * (t3 - .5) + nv[0] * nv[2] * (t4 - .5) + nv[1] * nv[2] * (t5 - .5)); den = np.where(sp > 0, 4 / np.maximum(sp, 1) * np.sqrt(q.clip(0, 1)), 0).clip(1 / 30, 1 / 8)
cell = lambda P: tuple(np.clip((P[i] // s).astype(int), 0, m - 1) for i, (s, m) in enumerate(zip((8, 4, 4), pap.shape)))
# the surfaces as points with a number, one a 2-voxel cell
if old:
    O = np.load(D + "/old.npy").astype("f8"); L = {(int(z) // 8, int(m), int(t)): r for r, (z, _, _, m, t) in enumerate(O)}; I = np.array([i for i in ((r, L.get((k[0] + 1, k[1], k[2]), -1), L.get((k[0], k[1], k[2] + 1), -1)) for k, r in L.items()) if min(i) >= 0]); X = O[:, :3] - o; p, u, v = X[I[:, 0]], X[I[:, 1]] - X[I[:, 0]], X[I[:, 2]] - X[I[:, 0]]; f = (np.linalg.norm(u, axis=1) < 48) & (np.linalg.norm(v, axis=1) < 24); p, u, v, m = p[f], u[f], v[f], O[I[f, 0], 3]
    seen_ = np.zeros(h, bool); P, M = [], []   # (only the first point of a cell is kept: the full set does not fit)
    for s in np.arange(0, 1, 1 / 24):
        for t in np.arange(0, 1, 1 / 6): c_ = p + s * u + t * v; i = np.floor(c_ / 2).astype(int); k = ((i >= 0) & (i < np.array(h))).all(1); k[k] = ~seen_[tuple(i[k].T)]; seen_[tuple(i[k].T)] = True; P.append(c_[k]); M.append(m[k])
    P = np.concatenate(P).T; M = np.concatenate(M).astype(int); BR = None
else:
    Z = np.load(FLD); num = Z["num"]; phi = Z["phi"].astype("f4") / 254; coh = Z["coh"]; S = np.where(num > -32768, num + phi, np.nan); P, M = [], []
    for ax in range(3):
        A1 = tuple(slice(0, -1) if v == ax else slice(None) for v in range(3)); E1 = tuple(slice(1, None) if v == ax else slice(None) for v in range(3)); u, v = S[A1], S[E1]; i = np.nonzero((np.floor(u) != np.floor(v)) & (abs(u - v) < .9)); c = np.maximum(np.floor(u[i]), np.floor(v[i])); p = np.stack(i).astype("f8") * 2 + 1; p[ax] += 2 * (c - u[i]) / (v[i] - u[i]); P.append(p); M.append(c.astype(int))
    P, M = np.concatenate(P, 1), np.concatenate(M)
G = np.full(h, -1, np.int32); i = np.floor(P / 2).astype(int); k = ((i >= 0) & (i < np.array(h)[:, None])).all(0); G[tuple(i[:, k])] = np.nonzero(k)[0]
def look(C, V, lim, want=None):   # the nearest surface along the normal within lim: its number and signed distance; with want: the one of that number if there
    best = np.full(C.shape[1], 1e9); dist = np.zeros(C.shape[1]); no = np.full(C.shape[1], -99999); t = np.cross(V.T, np.where(abs(V[0:1]) > .7, np.array([[0], [0], [1.]]), np.array([[1.], [0], [0]])).T).T; t /= np.linalg.norm(t, axis=0); t2 = np.cross(V.T, t.T).T; r = int(np.ceil(lim.max())) + 1
    for l in (0 * t, 2 * t, -2 * t, 2 * t2, -2 * t2):
        for s in range(-r, r + 1):
            i = np.floor((C + V * s + l) / 2).astype(int); f = ((i >= 0) & (i < np.array(h)[:, None])).all(0); k = np.where(f, G[tuple(np.clip(i[a_], 0, h[a_] - 1) for a_ in range(3))], -1); f &= k >= 0; e = np.zeros(C.shape[1]); e[f] = ((P[:, k[f]] - C[:, f]) * V[:, f]).sum(0); c = abs(e) + (0 if want is None else 100 * (M[k] != want)); w = f & (abs(e) <= lim) & (c < best); best[w] = c[w]; dist[w] = e[w]; no[w] = M[k[w]]
    return no, dist
XP = int(op("--x", -1)); z, y, x = np.nonzero(pap & (pl > .5)); z, y, x = (q_[(x == XP // 4) | (XP < 0)] for q_ in (z, y, x)); m = rng.choice(len(z), NW, replace=len(z) < NW); C = np.stack([z[m] * 8 + 4., y[m] * 4 + 2., x[m] * 4 + 2.]); V = nv[:, z[m], y[m], x[m]].astype("f8"); d = den[z[m], y[m], x[m]]; lean = np.degrees(np.arcsin(abs(V[0]).clip(0, 1))); no, e = look(C, V, .5 / d); has = no > -99999; inside = ((C > 26) & (C < n[:, None] - 26)).all(0); has0 = has[inside].mean(); w = np.nonzero(has & inside)[0]; C = C[:, w] + V[:, w] * e[w]; no = no[w]; V = V[:, w]; L0 = lean[w]; W = len(w); C0, V0, N0 = C.copy(), V.copy(), no.copy()
T = rng.normal(size=(3, W)); T[2] *= XP < 0; T -= (T * V).sum(0) * V; T /= np.linalg.norm(T, axis=0); run = np.zeros(W); sl = np.zeros(W); SL = []; end = np.array(["open"] * W, dtype="U12"); alive = np.ones(W, bool); FP = []; seen = lambda P_: ct[tuple(np.clip(P_[a_].astype(int), 0, n[a_] - 1) for a_ in range(3))]
for step in range(int(14 / VX / HOP)):
    j = np.nonzero(alive)[0]
    if not len(j): break
    c = C[:, j].copy(); v = V[:, j].copy(); t = T[:, j].copy(); torn = np.zeros(len(j), bool)
    for _ in range(int(HOP // 4)):   # along the CT's direction, 4 voxels at a time
        c += 4 * t; q = cell(c); nn = nv[(slice(None),) + q].astype("f8"); s = np.sign((nn * v).sum(0)); s[s == 0] = 1; good = pap[q] & (pl[q] > .4); torn |= ~good; v = np.where(good, nn * s, v); t -= (t * v).sum(0) * v; t /= np.linalg.norm(t, axis=0) + 1e-9
        if XP >= 0: t[2] = 0; c[2] = XP; t /= np.linalg.norm(t, axis=0) + 1e-9
    out = ~((c > 26) & (c < n[:, None] - 26)).all(0); dd = den[cell(c)]; got, e = look(c, v, .5 / dd, no[j]); ok = (got == no[j]) & ~out; st = np.where(out, "side", np.where(ok, "", np.where(torn, "tear", np.where(got == -99999, "gap", "jump")))).astype("U12")
    f = np.nonzero(st == "jump")[0]
    if len(f):   # the sheets a spacing to either side, before the hop and after
        D0 = den[cell(C[:, j[f]])]; ch = [look(c[:, f] + s * v[:, f] / dd[f], v[:, f], .45 / dd[f])[0] - look(C[:, j[f]] + s * V[:, j[f]] / D0, V[:, j[f]], .45 / D0)[0] for s in (-1, 1)]; un = (ch[0] != ch[1]) & (abs(ch[0]) < 50) & (abs(ch[1]) < 50); st[f[un]] = "dislocation"
    fl = np.isin(st, ["gap", "jump", "dislocation"] + (["tear"] if XP >= 0 else [])); FP += [(*c[:, k_], st[k_], L0[j[k_]]) for k_ in np.nonzero(fl)[0]]
    sl[j] = np.where(ok, sl[j] + e * dd, 0)
    if step % 10 == 9: SL.append(sl[alive & (run >= 9 * HOP)].copy()); sl[:] = 0
    run[j] += np.where(ok, HOP, HOP / 2 * (st != "")); C[:, j] = np.where(ok, c + v * e, C[:, j]); V[:, j] = np.where(ok, v, V[:, j]); T[:, j] = np.where(ok, t, T[:, j]); end[j] = np.where(ok, "open", st); alive[j[~ok]] = False
mm = run * VX; bad = np.isin(end, ["gap", "jump", "dislocation"])
def km(k, at):
    r, b = mm[k], bad[k]; s = 1.; q = np.argsort(r); r, b = r[q], b[q]; c = len(r) - np.arange(len(r)); return float(np.prod(np.where(b & (r < at), 1 - 1 / c, 1)))
def med(k): t = np.arange(.25, 14, .25); s = np.array([km(k, a_) for a_ in t]); return t[np.argmax(s < .5)] if (s < .5).any() else np.inf
print(f"{'old' if old else FLD}  hop {HOP:g}: papyrus with a surface {has0:.3f}; walks {W}, {mm.sum() / 10:.0f} cm, ended by " + ", ".join(f"{k} {int((end == k).sum())}" for k in ("gap", "jump", "dislocation", "tear", "side", "open")))
SL = np.concatenate(SL) if SL else np.zeros(1); print(f"the surface against the CT direction, summed over 10 hops ({10 * HOP * VX:.1f} mm): rms {SL.std():.2f} of a spacing, over 1 in {(abs(SL) > 1).mean():.3f} (a slide across a sheet; no fault here, the CT direction errs too)")
print("lean     walks  faults/cm: all   gap   jump  disloc |  followed 2 mm  5 mm  10 mm (x share with a surface)  median mm")
for lo, hi in ((0, 90), (0, 30), (30, 60), (60, 90)):
    k = (L0 >= lo) & (L0 < hi)
    if k.sum() < 50: continue
    c = mm[k].sum() / 10; h0 = has[inside & (lean >= lo) & (lean < hi)].mean(); print(f"{lo:2d}-{hi:2d}  {k.sum():6d}           {bad[k].sum() / c:5.2f} {(end[k] == 'gap').sum() / c:5.2f}  {(end[k] == 'jump').sum() / c:5.2f}  {(end[k] == 'dislocation').sum() / c:5.2f} |   {h0 * km(k, 2):.3f}+-{(km(k, 2) * (1 - km(k, 2)) / k.sum()) ** .5 * 2:.3f}  {h0 * km(k, 5):.3f}  {h0 * km(k, 10):.3f}   {med(k):.2f}")
# the next surface outwards and inwards along the CT's normal, from the walks' first places: its number is one more or less, or it is not
D0 = den[cell(C0)]; r_ = []
for s in (-1, 1): g_ = look(C0 + s * V0 / D0, V0, .45 / D0)[0]; r_.append(np.where(g_ > -99999, abs(g_ - N0), -1))
r_ = np.concatenate(r_); r_ = r_[r_ >= 0]; print(f"next surface along the normal: number apart by 0 {(r_ == 0).mean():.3f}, 1 {(r_ == 1).mean():.3f}, 2 {(r_ == 2).mean():.3f}, more {(r_ > 2).mean():.3f}")
Q = np.array([f[:3] for f in FP]).T
if not old and Q.size:   # where they sit against evenly drawn papyrus: tile borders, tiles that disagree, vague phase
    try:
        TT = np.load(D + "/tiles.npz"); to = TT["o"]; wo = TT["worth"]; R = np.stack([z * 8 + 4., y * 4 + 2., x * 4 + 2.])[:, rng.choice(len(z), 4000)]
        def ctx(q_): I_ = [((q_ - p_[:, None] >= 0) & (q_ - p_[:, None] < 192)).all(0) for p_ in to]; I_ = np.array(I_); edge = np.array([np.minimum(q_ - p_[:, None], 192 - q_ + p_[:, None]).min(0) for p_ in to]); return (I_ & (edge < 38)).any(0), (I_ & (wo[:, None] < .4 * np.median(wo))).any(0), (I_ & (wo[:, None] < .7 * np.median(wo))).any(0), coh[tuple(np.clip((q_[a_] // 2).astype(int), 0, h[a_] - 1) for a_ in range(3))] / 255.
        kd = np.array([f[3] for f in FP]); sets = [("papyrus", ctx(R), np.ones(4000, bool))] + [(k_, ctx(Q), kd == k_) for k_ in ("gap", "jump", "dislocation")]
        print("sits:         in a tiles' overlap   in a tile left out (worth < .4)   worth < .7   phase vague (coherence < .8)")
        for nm, r, k_ in sets:
            if k_.sum(): print(f"  {nm:12s} {r[0][k_].mean():.2f}   {r[1][k_].mean():.2f}   {r[2][k_].mean():.2f}   {(r[3][k_] < .8).mean():.2f}")
    except (KeyError, OSError): pass
np.savez(D + ("/faults-old" if old else "/faults-new") + ("-cut" if XP >= 0 else "") + ".npz", at=Q.T if Q.size else np.zeros((0, 3)), kind=np.array([f[3] for f in FP]), run=mm, end=end, start=C0.T)
