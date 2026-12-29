"""trueflat.py lay IN OUT | put IN OUT NEW [LAYER ..]: a strip's flat sheet made true (docs/wsm.md, "How true is the flat sheet"). IN.xyz.f4 or .npy, IN.g, IN.air, IN.txt; IN.hop.u8 (src/seam.c) and IN.rim.u8 (turnsteps.py), where there are any: nothing is held together or drawn between over these lines. UM: a voxel.
lay: every 4th node (.3 mm) is a point; each square of four has the lengths and the angle of its sides on the surface, and wants to lie flat with them, turned as it likes (as rigid as possible: turns and places by turns, ROUNDS 12). Trusted and likely ground counts 1; bridges, air, cuts and squares off by more than
  .6 to 1.6 count LOW (.02), their lengths held between .8 and 1.25 of the old layout's. The whole is held to the old places with HOLD (1e-5) a point, felt over some 60 cm only. Squares that fold over are held stronger to the old layout, until there are none. OUT.flat.npz: U (rows, columns, 2: along, up, in nodes of the old grid)
put: the surface on new rows and columns at equal steps on the true sheet: NEW.txt and .npy files: xyz, from_row, from_col (1/64 node, -1 none), and each LAYER (IN.LAYER.u8 or .npy) by the nearest node"""
import sys, os, time, numpy as np
[sys.path.insert(0, p) for p in ("/root/max/tools/bench/p3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "p3")) if os.path.isdir(p)]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ThreadPoolExecutor
NT = int(os.environ.get("NT", 16)); TP = ThreadPoolExecutor(NT); Q = 4; T0 = time.time(); say = lambda *a: print(f"{time.time() - T0:.0f} s:", *a, flush=True)
def get(o, e, t="u1", c=()):
    if os.path.exists(f"{o}.{e}.npy"): return np.load(f"{o}.{e}.npy", "r")
    f = f"{o}.{e}.{'f4' if t == 'f4' else 'u8'}"
    if not os.path.exists(f): return None
    h, w = map(int, open(o + ".txt").read().split()[:2]); return np.memmap(f, t, "r", shape=(h, w) + c)
def coarse(I):   # points: the mean of the known nodes of 4 x 4; how much of it is known ground; is there a cut in it
    X, g, air, hop, rim = get(I, "xyz", "f4", (3,)), get(I, "g"), get(I, "air"), get(I, "hop"), get(I, "rim"); h, w = g.shape; H, W = h // Q, w // Q; P = np.full((H, W, 3), np.nan, "f4"); K = np.zeros((H, W), "f4"); C = np.zeros((H, W), "u1")
    def f(j):
        a, b = j[0], j[-1] + 1; s = (slice(0, H * Q), slice(a * Q, b * Q)); G = np.asarray(g[s]); A = np.asarray(X[s]).astype("f8") * 2; any_ = np.isfinite(A[..., 0]) & (G > 0); kn = any_ & (G > 1)
        if air is not None: kn &= np.asarray(air[s]) == 0
        sq = lambda v: v.reshape(H, Q, b - a, Q, *v.shape[2:]).swapaxes(1, 2); n = sq(any_).sum((2, 3)); full = n == Q * Q; P[:, a:b] = np.where(full[..., None], sq(np.where(any_[..., None], A, 0)).sum((2, 3)) / np.maximum(n, 1)[..., None], np.nan); K[:, a:b] = sq(kn).mean((2, 3))
        if hop is not None: C[:, a:b] = (sq(np.asarray(hop[s])) & 3).any((2, 3))
        if rim is not None: C[:, a:b] |= sq(np.asarray(rim[s])).any((2, 3))   # a step of the turn's number: the two sides are two sheets
    list(TP.map(f, np.array_split(np.arange(W), 64))); return P, K, C > 0
def lay(I, O):
    from layfast import Solver, FAST; assert FAST is not None, "laysolve.so is missing"
    P, K, C = coarse(I); H, W = K.shape; on = np.isfinite(P[..., 0]); say(f"{H} x {W} points, {on.mean():.3f} there")
    A = [(P[:-1, 1:] - P[:-1, :-1]), (P[1:, 1:] - P[1:, :-1]), (P[1:, :-1] - P[:-1, :-1]), (P[1:, 1:] - P[:-1, 1:])]   # along low, along high, up left, up right
    e1, e2 = (A[0] + A[1]) / (2 * 8 * Q), (A[2] + A[3]) / (2 * 8 * Q); q = on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:] & on[1:, 1:]; a, b = np.linalg.norm(e1, axis=2), np.linalg.norm(e2, axis=2); co = np.where(q, (e1 * e2).sum(2) / np.maximum(a * b, 1e-9), 0); a, b = np.where(q, a, 1), np.where(q, b, 1)
    kn = np.minimum(np.minimum(K[:-1, :-1], K[1:, :-1]), np.minimum(K[:-1, 1:], K[1:, 1:])) > .5; cut = C[:-1, :-1] | C[1:, :-1] | C[:-1, 1:] | C[1:, 1:]; good = q & kn & ~cut & (a > .6) & (a < 1.6) & (b > .6) & (b < 1.6) & (abs(co) < .6)
    LOW = float(os.environ.get("LOW", .02)); w = np.where(good, 1, np.where(q, LOW, 0)).astype("f4"); lo = q & ~good; a = np.where(lo, a.clip(.8, 1.25), a); b = np.where(lo, b.clip(.8, 1.25), b); co = np.where(lo, co.clip(-.25, .25), co); say(f"squares that count: {good.sum() / q.sum():.4f}")
    E1, E2 = a.astype("c8"), (b * (co + 1j * np.sqrt(1 - co * co))).astype("c8")   # the square's sides laid flat: along on the real line; up is + imaginary where rows grow
    idx = np.full((H, W), -1, "i4"); idx[on] = np.arange(on.sum()); pad = np.pad(w, 1); wh, wv = (pad[1:, 1:-1] + pad[:-1, 1:-1]) / 2, (pad[1:-1, 1:] + pad[1:-1, :-1]) / 2   # an edge has half of each of its two squares
    eh, ev = wh > 0, wv > 0; ia = np.r_[idx[:, :-1][eh], idx[:-1][ev]]; ib = np.r_[idx[:, 1:][eh], idx[1:][ev]]; we = np.r_[wh[eh], wv[ev]]; r, c = np.nonzero(on); x = np.c_[r, c, 0 * r].astype("f8") * 8; hold = float(os.environ.get("HOLD", 1e-5)); U0 = np.arange(W)[None] + 1j * np.arange(H)[:, None]; U = U0.astype("c16"); n = len(r)
    S = Solver(x, ia, ib, we, e=(hold, hold), nt=NT); say(f"levels: {S.lv}"); extra = None; tol = float(os.environ.get("TOL", 1e-5))
    def turned(U, damp=0):
        W1, W2 = (U[:-1, 1:] - U[:-1, :-1] + U[1:, 1:] - U[1:, :-1]) / 2, (U[1:, :-1] - U[:-1, :-1] + U[1:, 1:] - U[:-1, 1:]) / 2; R = np.conj(E1) * W1 + np.conj(E2) * W2; R = np.where(q, R, 1); return (R / np.maximum(abs(R), 1e-9)).astype("c8"), W1, W2
    for k in range(int(os.environ.get("ROUNDS", 12))):
        R, W1, W2 = turned(U); en = (w * (abs(W1 - R * E1) ** 2 + abs(W2 - R * E2) ** 2)); det = (np.conj(W1) * W2).imag; off = np.sqrt(en[good].mean()); say(f"  round {k}: squares off their shape by {off:.4f} (root of the mean square); folded over {int(((det <= .1) & q).sum())}")
        t1, t2 = w * R * E1, w * R * E2; ph, pv = np.pad(t1, ((1, 1), (0, 0))), np.pad(t2, ((0, 0), (1, 1))); th, tv = (ph[1:] + ph[:-1]) / 2, (pv[:, 1:] + pv[:, :-1]) / 2   # what each edge wants, times its weight
        B = hold * U0; B = B.astype("c16"); B[:, 1:] += th; B[:, :-1] -= th; B[1:] += tv; B[:-1] -= tv; b_, x_ = B[on], U[on]; X, it, left = S(b_.view("f8").reshape(-1, 2), x_.view("f8").reshape(-1, 2), tol, 60); d = X.view("c16")[:, 0] - x_; U[on] = X.view("c16")[:, 0]; say(f"    {it} steps, moved by up to {abs(d).max() * Q * 8 * UM / 1000:.2f} mm, mean {abs(d).mean() * Q * 8 * UM / 1000:.3f}")
        if abs(d).mean() * Q * 8 * UM < 2: break   # 2 um
    R, W1, W2 = turned(U); det = (np.conj(W1) * W2).imag; bad = (det <= .1) & q; say(f"laid; folded over {int(bad.sum())} squares, of them on good ground {int((bad & good).sum())}")
    from scipy.ndimage import gaussian_filter, binary_dilation; D = U - U0; D[~on] = 0
    for k in range(12):   # where it folds: its shifts smoothed in a rim round the place, wider each time, until nothing folds
        if not bad.any(): break
        z = np.zeros((H, W), bool); z[:-1, :-1] |= bad; z[1:, 1:] |= bad; z[1:, :-1] |= bad; z[:-1, 1:] |= bad; m = binary_dilation(z, iterations=3 + 2 * k); s = 1.5 + k; o = np.maximum(gaussian_filter(on.astype("f4"), s), 1e-3); sm = (gaussian_filter(np.where(on, D.real, 0), s) + 1j * gaussian_filter(np.where(on, D.imag, 0), s)) / o; f = gaussian_filter(m.astype("f4"), 1.5); D = np.where(on, D * (1 - f) + sm * f, 0); V = U0 + D; W1, W2 = (V[:-1, 1:] - V[:-1, :-1] + V[1:, 1:] - V[1:, :-1]) / 2, (V[1:, :-1] - V[:-1, :-1] + V[1:, 1:] - V[:-1, 1:]) / 2; bad = ((np.conj(W1) * W2).imag <= .1) & q; say(f"  folds smoothed out, {k}: {int(bad.sum())} left")
    U = U0 + D; U[~on] = np.nan; np.savez(O + ".flat.npz", U=U.astype("c8"), good=good, Q=Q); say(f"shifted by up to {np.nanmax(abs(D)) * Q * 8 * UM / 1000:.1f} mm, median {np.nanmedian(abs(D[on])) * Q * 8 * UM / 1000:.2f}; along {np.ptp(D.real[on]) * Q * 8 * UM / 1000:.1f} mm, up {np.ptp(D.imag[on]) * Q * 8 * UM / 1000:.1f}")
UM = float(os.environ.get("UM", 9.362))
def put(I, O, NEW, layers):
    from scipy.ndimage import map_coordinates, distance_transform_edt
    Z = np.load(O + ".flat.npz"); U = Z["U"].astype("c16"); H, W = U.shape; U0 = np.arange(W)[None] + 1j * np.arange(H)[:, None]; D = U - U0; no = np.isnan(D.real); i = distance_transform_edt(no, return_distances=False, return_indices=True); D = D[tuple(i)]; D = np.stack([D.imag, D.real]).astype("f4") * Q   # rows, columns, in nodes; beyond the ground as at its rim
    X, g, hop, rim = get(I, "xyz", "f4", (3,)), get(I, "g"), get(I, "hop"), get(I, "rim"); h, w = g.shape; r0, c0 = int(np.floor(min(D[0, 0].min(), 0))), int(np.floor(min(D[1, :, 0].min(), 0))); r1, c1 = int(np.ceil(max(D[0, -1].max(), 0))) + h, int(np.ceil(max(D[1, :, -1].max(), 0))) + w; nh, nw = r1 - r0, c1 - c0; off = (Q - 1) / 2; say(f"{h} x {w} -> {nh} x {nw} nodes")
    open(NEW + ".txt", "w").write(f"{nh} {nw} 0 0 4\n"); mk = lambda e, ty, *q: np.lib.format.open_memmap(f"{NEW}.{e}.npy", "w+", ty, (nh, nw) + q); N = mk("xyz", "f4", 3); fr, fc = mk("from_row", "i4"), mk("from_col", "i4"); L = [(get(I, e), mk(e, get(I, e).dtype)) for e in layers]
    def f(a):
        b = min(a + 1024, nw); R, C = np.meshgrid(np.arange(nh) + r0, np.arange(a, b) + c0, indexing="ij"); R, C = R.astype("f4"), C.astype("f4"); r, c = R.copy(), C.copy(); j0 = max(int((a + c0 - 4096) // Q), 0); j1 = min(int((b + c0 + 4096) // Q) + 1, W); d = D[:, :, j0:j1]
        gd = [np.gradient(d[k], axis=x) / Q for k in (0, 1) for x in (0, 1)]; at = lambda a, p: map_coordinates(a, p, order=1, mode="nearest")
        for k in range(16):   # Newton's steps, the first ones plain, none over 12 nodes
            p = [(r - off) / Q, (c - off) / Q - j0]; er, ec = R - r - at(d[0], p), C - c - at(d[1], p)
            if k > 2: a_, b_, c_, d_ = 1 + at(gd[0], p), at(gd[1], p), at(gd[2], p), 1 + at(gd[3], p); q_ = np.maximum(a_ * d_ - b_ * c_, .1); er, ec = (d_ * er - b_ * ec) / q_, (a_ * ec - c_ * er) / q_
            r += (er * (.9 if k > 2 else .6)).clip(-12, 12); c += (ec * (.9 if k > 2 else .6)).clip(-12, 12)
        p = [(r - off) / Q, (c - off) / Q - j0]; miss = np.maximum(abs(R - r - at(d[0], p)), abs(C - c - at(d[1], p)))
        ir, ic = np.floor(r).astype("i4"), np.floor(c).astype("i4"); ok = (ir >= 0) & (ic >= 0) & (ir + 1 < h) & (ic + 1 < w); ir, ic = ir.clip(0, h - 2), ic.clip(0, w - 2); m0, m1 = int(ic.min()), int(ic.max()) + 2; A = np.asarray(X[:, m0:m1]); jc = ic - m0; u, v = (r - ir)[..., None], (c - ic)[..., None]; nr, nc = ir + (u[..., 0] > .5), jc + (v[..., 0] > .5)
        q = [A[ir, jc], A[ir, jc + 1], A[ir + 1, jc], A[ir + 1, jc + 1]]; near = A[nr, nc]; Y = (q[0] * (1 - v) + q[1] * v) * (1 - u) + (q[2] * (1 - v) + q[3] * v) * u; use = np.isfinite(Y[..., 0]) 
        if hop is not None: hh = np.asarray(hop[:, m0:m1]); use &= (((hh[ir, jc] | hh[ir + 1, jc]) & 1) | ((hh[ir, jc] | hh[ir, jc + 1]) & 2)) == 0
        if rim is not None: rr = np.asarray(rim[:, m0:m1]); use &= (rr[ir, jc] | rr[ir + 1, jc] | rr[ir, jc + 1] | rr[ir + 1, jc + 1]) == 0
        Y = np.where(use[..., None], Y, near); Y[~ok] = np.nan; N[:, a:b] = Y; k = ok & np.isfinite(Y[..., 0]); fr[:, a:b] = np.where(k, np.rint(r * 64), -1); fc[:, a:b] = np.where(k, np.rint(c * 64), -1)
        for s, t in L: s_ = np.asarray(s[:, m0:m1]); t[:, a:b] = np.where(k, s_[nr, nc], 0)
        return np.array([k.sum(), (k & (miss > .1)).sum(), (k & (miss > 1)).sum()])
    e = list(TP.map(f, range(0, nw, 1024))); e = np.sum(e, 0); say(f"put on the new grid; places found but for more than .1 node on {e[1] / e[0]:.5f}, 1 node on {e[2] / e[0]:.5f}")
if __name__ == "__main__":
    if sys.argv[1] == "lay": lay(*sys.argv[2:4])
    else: put(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
