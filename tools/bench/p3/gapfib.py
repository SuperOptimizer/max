"""gapfib.py holes|trace OUT LAY.npz [NP]: fibres carried across a gap (docs/wsm.md, "Fibres across a gap"). OUT: the strip with fibpat.py's patterns.
trace: single fibres followed from segment to segment (1.5 mm), .11 mm sideways and one depth (19 um) at most, one segment missing allowed: how long they get on trusted ground, beside the same between segments that do not belong together.
holes: holes of 2.4, 5, 10, 20 mm are thought into known ground whose sheet is known; the bundle on the near side (5 mm across the fibres, 11 depths, the last 3 mm before the hole) is laid against that on the far side, on its own sheet and on the sheets one and two turns up and down at the same place: the best path over the bundle's width of sideways shift and depth, both free to change slowly (a price a change). Horizontal fibres for holes along the strip, upright ones for holes up it. The prices are set on turns whose number ends in 0 - 2; read on those ending in 5 - 7. OUT-gap.npz: every hole's five scores"""
import sys, os, numpy as np
from multiprocessing import Pool
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
MODE, O, L = sys.argv[1:4]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 16; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]; C2, R2, ND, H2, W2, CS = map(int, open(O + "-pat.txt").read().split()); F0 = np.memmap(O + "-pat0.i1", "i1", "r", shape=(C2, ND, H2)); F1 = np.memmap(O + "-pat1.i1", "i1", "r", shape=(R2, ND, W2)); G = np.memmap(O + ".g.u8", "u1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))
FP = 37.448e-3; HB = 134; SEG = CS * FP; DS = (2.4, 5., 10., 20.); ST = 8; PR = [(.0, .0), (.5, .5), (1., 1.), (2., 2.), (4., 4.), (1e3, 1e3)]   # FP: mm a fine pixel; HB: the bundle, 5 mm; SEG: mm between segments
S = np.load(O + "-slant.npz"); A = np.zeros((h // 32 + 3, w // 32 + 3), "f4"); A[S["at"][:, 0] // 32, S["at"][:, 1] // 32] = np.where(S["sure"] > 6, S["slant"], 0)
def bundle(ax, k, m, sgn, ex, n=3):   # n segments from segment k on in direction sgn, along the fibres' slant; middle m (fine pixels) across, +- HB / 2 + ex
    F, N, B = (F0, C2, H2) if ax == 0 else (F1, R2, W2); ks = k + sgn * np.arange(n); a, b = m - HB // 2 - ex, m + HB // 2 + ex
    if ks.min() < 0 or ks.max() >= N or a < 40 or b + 40 > B: return None
    v, u = (m // 2, (k * CS + CS // 2) // 2) if ax == 0 else ((k * CS + CS // 2) // 2, m // 2); t = np.tan(np.radians(A[min(v, h - 1) // 32, min(u, w - 1) // 32])) * (1 if ax == 0 else -1); P = np.stack([np.asarray(F[q][:, a + o:b + o]) for q in ks for o in [int(round((q - k) * CS * t))]]).astype("f4"); K = P > -128
    if K[:, ND // 2].mean() < .85: return None
    return (np.where(K, P, 0) / 60).sum(0) / np.maximum(K.sum(0), 1)
def norm(P): return P / np.sqrt((P ** 2).mean() + 1e-6)
def paths(Lb, Rb, pr, dz=2):   # Lb [n, depths, HB], Rb [n, depths, HB + 2 ex]: the best path's sum for each price
    n, Z, H_ = Lb.shape; M = Rb.shape[2] - H_ + 1; E = np.zeros((n, H_, M, 2 * dz + 1), "f4")
    for d in range(-dz, dz + 1):
        l, r = Lb[:, max(0, -d):Z - max(0, d)], Rb[:, max(0, d):Z - max(0, -d)]
        for s in range(M): E[:, :, s, d + dz] = np.einsum("nzr,nzr->nr", l, r[:, :, s:s + H_]) / Z
    out = []
    for a, b in pr:
        V = E[:, 0].copy()
        for r in range(1, H_):
            U = V.copy(); U[:, 1:] = np.maximum(U[:, 1:], V[:, :-1] - a); U[:, :-1] = np.maximum(U[:, :-1], V[:, 1:] - a); T_ = U.copy(); T_[:, :, 1:] = np.maximum(T_[:, :, 1:], U[:, :, :-1] - b); T_[:, :, :-1] = np.maximum(T_[:, :, :-1], U[:, :, 1:] - b); V = T_ + E[:, r]
        out.append(V.reshape(n, -1).max(1) / H_)
    return np.stack(out, 1)
def there(p, n_, T0, d):   # the pixel at place p on the sheet d turns on
    dd, t = TR.query(np.r_[p, (T0 + d) * 200.])
    if dd > 40 * max(abs(d), 1) or abs(T[t] - T0 - d) > .1: return None
    v, u = py[t] * ST + ST // 2, px_[t] * ST + ST // 2; a, b = max(v - 8, 0), max(u - 8, 0); W = np.asarray(X[a:v + 9, b:u + 9]) - p; W = W - (W @ n_)[..., None] * n_; e = (W ** 2).sum(2); e[~np.isfinite(e)] = 1e9; i, j = np.unravel_index(e.argmin(), e.shape); return a + i, b + j
def job(a):
    s, n, ax = a; rng = np.random.default_rng(s); B = {D: [] for D in DS}
    for i in rng.choice(OK_, n):
        v, u = py[i] * ST + ST // 2, px_[i] * ST + ST // 2; k, m = ((2 * u) // CS, 2 * v) if ax == 0 else ((2 * v) // CS, 2 * u); l = bundle(ax, k, m, -1, 0)
        if l is None: continue
        t = np.tan(np.radians(A[v // 32, u // 32])) * (1 if ax == 0 else -1)
        for D in DS:
            g = int(round(D / SEG)) + 1; k2 = k + g; m2 = m + int(round(g * CS * t)); v2, u2 = (m2 // 2, (k2 * CS + CS // 2) // 2) if ax == 0 else ((k2 * CS + CS // 2) // 2, m2 // 2); ex = int((.3 + D * np.tan(np.radians(3))) / FP)
            if not (4 <= v2 < h - ST and 4 <= u2 < w - ST): continue
            j = IX[v2 // ST, u2 // ST]; line = IX[np.linspace(v, v2, 2 * g).astype(int) // ST, np.linspace(u, u2, 2 * g).astype(int) // ST]
            if (line < 0).any() or (GP[line] < 2).any() or GP[i] < 3 or GP[j] < 3: continue   # known all the way, trusted at both ends
            p = np.asarray(X[v2, u2]); n_ = np.cross(X[v2, u2 + 3] - X[v2, u2 - 3], X[v2 + 3, u2] - X[v2 - 3, u2]); n_ = n_ / max(np.linalg.norm(n_), 1e-9)
            if not np.isfinite(n_).all() or not np.isfinite(p).all(): continue
            c = []
            for d in (0, 1, -1, 2, -2):
                q = (v2, u2) if d == 0 else there(p, n_, T[j], d)
                if q is None: c.append(None); continue
                o = rng.integers(-4, 5); kk, mm = ((2 * q[1]) // CS, 2 * q[0] + o) if ax == 0 else ((2 * q[0]) // CS, 2 * q[1] + o); c.append(bundle(ax, kk, mm, 1, ex))
            if c[0] is None or (c[1] is None and c[2] is None): continue
            B[D].append((i, l, c))
    out = []
    for e, D in enumerate(DS):
        b = B[D]
        for q in range(0, len(b), 48):
            x = b[q:q + 48]; ii = [(r, y) for r in range(len(x)) for y in range(5) if x[r][2][y] is not None]; Lb = np.stack([norm(x[r][1]) for r, y in ii]); Rb = np.stack([norm(x[r][2][y]) for r, y in ii]); P = paths(Lb, Rb, PR); Z_ = np.full((len(x), 5, len(PR)), np.nan, "f4"); Z_[tuple(np.array(ii).T)] = P
            for r in range(len(x)): i = x[r][0]; pk = x[r][1]; nl = ((pk == maximum_filter(pk, (3, 5))) & (pk > .5)).sum(); out.append(np.r_[ax, e, T[i], px_[i], py[i], nl, Z_[r].ravel()])
    return np.array(out, "f4").reshape(-1, 6 + 5 * len(PR))
def trace(a):   # lengths of fibres, in segments of 1.5 mm; true or with segments that do not belong together
    ax, k0, k1, fake = a; F, N = (F0, C2) if ax == 0 else (F1, R2); rng = np.random.default_rng(k0); live = []; done = []; step = 2
    for k in range(k0, k1, step):
        kk = k if not fake else int(rng.integers(10, N - 10)); P = np.asarray(F[kk]).astype("i2"); pk = (P == maximum_filter(P, (3, 5))) & (P > 30); z, r = np.nonzero(pk); c0 = min((k * CS + CS // 2) // 2, (w if ax == 0 else h) - 1); m = r // 2 < (h if ax == 0 else w); z, r = z[m], r[m]; v, u = (r // 2, np.full(len(r), c0)) if ax == 0 else (np.full(len(r), c0), r // 2); g = np.asarray(G[:, c0])[v] if ax == 0 else np.asarray(G[c0])[u]; t = np.tan(np.radians(A[v // 32, u // 32])) * (1 if ax == 0 else -1); used = np.zeros(len(z), bool); new = []; o = np.argsort(r, kind="stable"); rs = r[o]
        for (z1, r1, t1, n, miss, tr, s0) in sorted(live, key=lambda q: -q[3]):
            y = r1 + t1 * CS * step * (miss + 1); lo, hi = np.searchsorted(rs, [y - 3 - 2 * miss, y + 3.01 + 2 * miss]); c = [i for i in o[lo:hi] if not used[i] and abs(z[i] - z1) <= 1 + miss]
            if c: i = min(c, key=lambda i: abs(r[i] - y) + abs(z[i] - z1)); used[i] = True; new.append((z[i], r[i], t[i], n + 1 + miss, 0, tr and g[i] == 3, s0))
            elif miss < 1: new.append((z1, r1, t1, n, miss + 1, tr, s0))
            else: done.append((n, tr))
        live = new + [(z[i], r[i], t[i], 1, 0, g[i] == 3, k) for i in range(len(z)) if not used[i]]
    return np.array(done, "i4").reshape(-1, 2)
if __name__ == "__main__":
    if MODE == "trace":
        for ax, nm in ((0, "horizontal"), (1, "upright")):
            for fake in (False, True):
                jobs = [(0, k, k + 400, fake) for k in np.linspace(100, C2 - 500, 48).astype(int)] if ax == 0 else [(1, 0, R2, fake)]
                with Pool(NP) as p: D = np.concatenate(p.map(trace, jobs, 1))
                for nm2, k in (("all known ground", D[:, 0] > 0), ("wholly trusted", D[:, 1] == 1)):
                    n = D[k, 0]; m = np.repeat(n, n); print(f"{nm}{', segments that do not belong together' if fake else ''}, {nm2}: {len(n)} fibres, mm at 10/50/90 %: {np.percentile(n, [10, 50, 90]) * 2 * SEG if len(n) else 0}; the fibre a point lies on: {np.percentile(m, [10, 50, 90]) * 2 * SEG if len(m) else 0}", flush=True)
        sys.exit()
    Z = np.load(L); P = np.asarray(X[ST // 2::ST, ST // 2::ST]); g = np.isfinite(P[..., 0]) & (np.asarray(G[ST // 2::ST, ST // 2::ST]) >= 1); py, px_ = np.nonzero(g); P = P[g]; GP = np.asarray(G[ST // 2::ST, ST // 2::ST])[g]; lf = Z["leaf"] == 0; _, i = cKDTree((Z["U"][lf] - [u0, v0]) / Q).query(np.stack([px_, py], 1) * ST + ST // 2, workers=16); T = Z["T"][lf][i].astype("f8"); IX = np.full(g.shape, -1); IX[py, px_] = np.arange(len(P)); TR = cKDTree(np.c_[P, T * 200.]); e = np.floor(T).astype(int) % 10; OK_ = np.nonzero((GP == 3) & ((e < 3) | ((e >= 5) & (e < 8))))[0]; print(len(OK_), "trusted places", flush=True)
    N = int(os.environ.get("N", 40000))
    with Pool(NP) as p: R = np.concatenate(p.map(job, [(s, 250, s % 2) for s in range(N // 250)], 1))
    np.savez(O + "-gap.npz", R=R, prices=np.array(PR)); e = np.floor(R[:, 2]).astype(int) % 10; tune, test = e < 3, e >= 5; V = R[:, 6:].reshape(len(R), 5, -1); dif = lambda k, c: np.concatenate([(V[k, 0, c] - V[k, j, c])[np.isfinite(V[k, j, c])] for j in (1, 2)])
    for ax, nm in ((0, "horizontal"), (1, "upright")):
        for q, D in enumerate(DS):
            m = (R[:, 0] == ax) & (R[:, 1] == q)
            if (m & tune).sum() < 100: print(nm, D, "too few", (m & tune).sum()); continue
            dp = [dif(m & tune, c).mean() / dif(m & tune, c).std() for c in range(len(PR))]; c = int(np.argmax(dp)); k = m & test; d = dif(k, c); s0 = V[k][:, 0, c]; best = np.mean(s0 > np.max(np.where(np.isfinite(V[k][:, 1:, c]), V[k][:, 1:, c], -9), 1)); x = s0 - np.nanmean(V[k][:, 1:3, c], 1); x = x[np.random.default_rng(0).permutation(len(x))]; t = "; ".join(f"{n} bundles {np.mean(x[:len(x) // n * n].reshape(-1, n).mean(1) > 0):.3f}" for n in (4, 32) if len(x) > n * 5); nl = R[k][:, 5]; b = np.quantile(nl, [1 / 3, 2 / 3]); y = "; ".join(f"{nm2} {np.mean(dif(k2, c) > 0):.3f}" for nm2, k2 in ((f"under {b[0]:.0f} lines", k & (R[:, 5] < b[0])), ("between", k & (R[:, 5] >= b[0]) & (R[:, 5] <= b[1])), (f"over {b[1]:.0f}", k & (R[:, 5] > b[1]))) if k2.sum() > 30)
            print(f"{nm}, hole {D} mm: {k.sum()} read, d' by price {np.round(dp, 2)} (set on {(m & tune).sum()} others), price {PR[c]}: own beats one neighbour {np.mean(d > 0):.3f}, best of five {best:.3f}; {t}; {y}", flush=True)
