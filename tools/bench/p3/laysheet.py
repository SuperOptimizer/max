"""laysheet.py J HOME NUM.n OUT K K ...: the whole sheet of slabs K .. laid flat at once (docs/wsm.md, "The complete unwrap"). Its points are the patches with a surface (sheetgeo.py: bits of sheet about .3 mm wide), hung together by met links along the sheet (joinslabs.py's joint numbers NUM.n).
1. an upright direction on the sheet: the scroll's axis where the sheet stands, carried along the sheet where it lies or folds (each point's direction against its neighbours', turned with the sheet: least squares);
2. places in the plane: each link its own length and direction; length along by the turn number and the angle about the centre line, height by z hold the loose parts, weakly; then a few rounds in which the directions follow the places (as rigid as possible).
With FIB="LAY.npz OUT" (an earlier layout and its picture, read by fibreslant.py) or FIB=J (J/K.fib.npy, made by laysheet.py dirs) the directions are the fibres' own where they are known, carried on elsewhere, and the rounds are held to them (FL, 1).
OUT.npz: node (patch), U (cells: along, up), E (2 x 3: along and up in the scroll), T (turns), part, the links a b w. Prints lengths, stretch, and how many parts there are"""
import sys, os, time, ctypes, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
from layfast import FAST, Ptr, Solver, at_, together
from scipy.sparse import csr_matrix, coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter1d
C = J.C; say = J.say
from concurrent.futures import ThreadPoolExecutor
NT = int(os.environ.get("NT", 16)); TOL = float(os.environ.get("TOL", .3 if FAST else 1))   # how much is left when the solvers stop, of the bars below: its steps are cheap
TP = ThreadPoolExecutor(NT)
TWO = ThreadPoolExecutor(2)   # the two axes at once; their products go through TP
def cuts(n): return np.linspace(0, n, 4 * NT + 1).astype("i8") if n > 200000 else np.array([0, n])
def each(f, n):   # f(slice) over all of n, by threads: numpy lets them run at once
    c = cuts(n); r = [f(slice(0, n))] if len(c) == 2 else list(TP.map(lambda i: f(slice(c[i], c[i + 1])), range(len(c) - 1))); return r
def fill(n, f, *shape, t="f8"):   # f(slice) for all of n, by threads, put together
    o = np.empty((n,) + shape, t)
    def g(k): o[k] = f(k)
    each(g, n); return o
class Par:   # a matrix in slices of rows, its product by threads (scipy lets them run at once)
    def __init__(s, A): A = A.tocsr(); n = A.shape[0]; s.shape = A.shape; c = np.unique(np.searchsorted(A.indptr, np.linspace(0, A.nnz, 4 * NT + 1)).clip(0, n)) if n > 50000 else np.array([0, n]); c[0], c[-1] = 0, n; s.c = c; s.p = [A[a:b] for a, b in zip(c, c[1:])]; s.t = A.dtype
    def over(s, f, x):   # f(slice of rows, product there), each slice's result put in its place
        if len(s.p) == 1: return f(slice(0, s.shape[0]), s.p[0] @ x)
        y = np.empty((s.shape[0],) + x.shape[1:], np.result_type(s.t, x.dtype))
        def g(i): k = slice(s.c[i], s.c[i + 1]); y[k] = f(k, s.p[i] @ x)
        list(TP.map(g, range(len(s.p)))); return y
    def __matmul__(s, x): return s.over(lambda k, v: v, x)
    def less(s, x, r): return s.over(lambda k, v: r[k] - v, x)   # r - A x
    def step(s, x, d, r): return s.over(lambda k, v: x[k] + d[k] * (r[k] - v), x)   # x + d (r - A x)
    def onto(s, x, e): return s.over(lambda k, v: x[k] + v, e)   # x + A e
class Multi:   # preconditioner: smoothed aggregation: points gathered by cubes where they hang together, three points across. weak: a link lighter than that part of its two ends' weights does not hold a lot together (at .0005 lots hung together by a thread, and the solver needed three times the steps)
    def __init__(s, L, x, weak=.05, turn=False):   # turn: links that turn (upright()): each lot as one after its points have settled among themselves
        s.lv, s.nz, s.rho = [], [], []; h = 48.; L = L.tocsr()
        while L.shape[0] > 12000 and len(s.lv) < 9 and h < 1e7:
            n = L.shape[0]; d = L.diagonal().real; G = L.tocoo(); o = G.row < G.col; q = np.floor(x / h).astype("i8"); q -= q.min(0); m = q.max(0) + 1; key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]; a, b, v = G.row[o], G.col[o], abs(G.data[o]) if turn else -G.data[o]; e = (key[a] == key[b]) & (v > weak * np.sqrt(d[a] * d[b])); k, l = connected_components(csr_matrix((np.ones(e.sum(), "i1"), (a[e], b[e])), (n, n)), False); del a, b, v, o
            weak /= 2   # the coarser, the more links a point, and the lighter each: with one bar for all, five slabs stood still at tens of thousands of lots, too many for the last level
            if k > .8 * n: h *= 2; continue
            p = np.ones(n)
            if turn:
                e = (l[G.row] == l[G.col]) & (G.row != G.col); Wi = Par(csr_matrix((-G.data[e], (G.row[e], G.col[e])), (n, n)))
                for _ in range(20): p = Wi @ p + (.05 * d) * p; p /= np.maximum(abs(p), 1e-300)
                del Wi
            del G; y = np.random.default_rng(1).normal(size=n)
            for _ in range(12): y = (L @ y) / d; rho = np.linalg.norm(y); y /= rho   # the largest step the smoother may take
            om = (1.25 / (1.05 * rho) / d)[:, None]; P = csr_matrix((p, (np.arange(n), l)), (n, k)); P = (P - diags(om[:, 0]) @ (L @ P)).tocsr(); Pt = P.conj().T.tocsr(); s.lv.append((Par(L), Par(P), Par(Pt), om)); s.nz.append(L.nnz); s.rho.append(round(float(rho), 2)); c = np.bincount(l); x = np.stack([np.bincount(l, x[:, i]) / c for i in range(3)], 1); L = (Pt @ (L @ P)).tocsr(); h *= 3.
        s.d = L.diagonal().real[:, None]; s.lu = splu((L + diags(np.full(L.shape[0], 1e-13 * s.d.max()))).tocsc()) if L.shape[0] < 30000 else None; s.n0 = L.shape[0]; s.fill = sum(s.nz) / max(sum(s.nz[:1]), 1)
    def __call__(s, r, i=0):
        if i == len(s.lv): return s.lu.solve(r) if s.lu else r / s.d   # too many lots for a direct answer (its factors would fill the memory): more steps instead
        L, P, Pt, d = s.lv[i]; x = np.empty(r.shape, np.result_type(d, r))
        def f(k): x[k] = d[k] * r[k]
        each(f, len(x)); x = L.step(x, d, r); x = P.onto(x, s(Pt @ L.less(x, r), i + 1)); x = L.step(x, d, r); return L.step(x, d, r)
def pcg(A, B, X, M, tol=2e-5, its=150):   # columns together, one step length: as many as one likes
    n = len(B); dot_ = lambda U, V: float(sum(each(lambda k: (U[k].conj() * V[k]).real.sum(), n))); R = B - A(X); Z = M(R); P = Z.astype(np.result_type(Z, "f8")); rz = dot_(R, Z); b0 = max(np.sqrt(dot_(B, B)), 1e-30); X = X.astype(P.dtype); R0 = np.empty_like(R)
    for i in range(its):
        Q = A(P); a = rz / max(dot_(P, Q), 1e-300)
        def f(k): X[k] += a * P[k]; R0[k] = R[k]; R[k] -= a * Q[k]; return (abs(R[k]) ** 2).sum()
        rr = np.sqrt(sum(each(f, n)))
        if rr < tol * b0: break
        Z = M(R); r2 = float(sum(each(lambda k: ((R[k] - R0[k]).conj() * Z[k]).real.sum(), n))); be = r2 / rz
        def g(k): P[k] = Z[k] + be * P[k]
        each(g, n); rz = dot_(R, Z)
    return X, i + 1, np.sqrt(dot_(R, R)) / b0
two = lambda z: z.astype("c16").view("f8").reshape(-1, 2)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); dot = lambda a, b: np.einsum("ij,ij->i", a, b)
def parts(n, a, b):   # what hangs together, numbered by first points
    if not FAST: return connected_components(csr_matrix((np.ones(len(a), "i1"), (a, b)), (n, n)), False)[1]
    a, b = (np.ascontiguousarray(v, "i8") for v in (a, b)); o = np.empty(n, "i4"); FAST.hang(ctypes.c_int64(n), ctypes.c_int64(len(a)), *map(at_, (a, b, o))); return o
def frames(n):   # upright and along by the scroll's axis: along x up = the way the count grows
    z = np.zeros_like(n); z[:, 0] = 1; t = z - n[:, :1] * n; s = np.linalg.norm(t, axis=1); g = np.zeros_like(n); g[:, 1] = 1; t = np.where(s[:, None] > 1e-3, t, g - n[:, 1:2] * n); v = unit(t); return np.cross(v, n), v, s
def upright(x, n, a, b, w, eps, F=None, fk=.1):   # F: the direction of the fibres along the strip, where it is known (else 0): asked for with fk of a point's own links
    m = len(n); q = fill(m, lambda k: np.concatenate([v.reshape(-1, c) for v, c in zip(frames(n[k]), (3, 3, 1))], 1), 7); u0, v0, s = q[:, :3], q[:, 3:6], q[:, 6]
    def turn(k):   # turn n_b onto n_a, and with it b's own axes
        i, j = a[k], b[k]; r = np.cross(n[j], n[i]); c = dot(n[i], n[j]); t = u0[j]; t = t * c[:, None] + np.cross(r, t) + r * (dot(r, t) / np.maximum(1 + c, .05))[:, None]; p = dot(t, u0[i]) + 1j * dot(t, v0[i]); return p / np.maximum(abs(p), 1e-9)
    ph = fill(len(a), turn, t="c16"); d = np.bincount(a, w, m) + np.bincount(b, w, m); e = eps * s ** 2 + 1e-9; q = e * 1j
    if F is not None:
        def known(k): N = n[k]; t = F[k] - dot(F[k], N)[:, None] * N; g = np.linalg.norm(t, axis=1) > .5; t = np.cross(N, unit(t)); f = dot(t, u0[k]) + 1j * dot(t, v0[k]); return np.where(g, f / np.maximum(abs(f), 1e-9), 0)
        f = fill(m, known, t="c16"); fw = fk * d * (f != 0); q = q + fw * f; e = e + fw
    dg = d + e; its = int(os.environ.get("UP", 300))
    if FAST: M = Solver(x, a, b, w * ph, d=dg, nt=NT); z, i, left = M(two(q), two(np.full(m, 1j)), 1e-5 * TOL, its); z = z.view("c16")[:, 0]; left = left[0]
    else: W = csr_matrix((np.r_[w * ph, w * ph.conj()], (np.r_[a, b], np.r_[b, a])), (m, m)); M = Multi(diags(dg.astype("c16")) - W, x, turn=True); W = Par(W); dg = dg[:, None]; z, i, left = pcg(lambda z: dg * z - W @ z, q[:, None], np.full((m, 1), 1j), M, 1e-5 * TOL, its); z = z[:, 0]
    del M   # 1e-5: held by fibres, 1e-2 left a hundredth of the points over 20 degrees off (without them it would do)
    say(f"upright directions: {i} steps, left {left:.1e}; agreement with the axis {np.mean(z.imag / np.maximum(abs(z), 1e-9) * (s > .5)) / np.mean(s > .5):.3f}, strength {np.median(abs(z)):.2f}; turned round by more than a right angle against it {np.mean((z.imag < 0)[s > .5]):.4f}"); z = z / np.maximum(abs(z), 1e-9); v = z.real[:, None] * u0 + z.imag[:, None] * v0; return np.stack([np.cross(v, n), v], 1)
def lay(x, n, E, a, b, w, T, z, held=None, rounds=3, eu=2e-8, ev=float(os.environ.get("EV", 3e-5))):
    m = len(x); d = fill(len(a), lambda k: x[b[k]] - x[a[k]], 3); X = np.zeros((m, 2)); M = None; dT = T[b] - T[a]; E0 = E
    for q in range(rounds + 1):
        if q == 0 or not FAST: g = fill(len(a), lambda k: .5 * np.einsum("ijk,ik->ij", E[a[k]] + E[b[k]], d[k]), 2)
        if q == 0:   # how much length a turn holds, by turn; how much height a cell of z
            k = np.sign(g[:, 0]); lo = np.floor(T.min()); B = 8; nb = int((np.ceil(T.max()) - lo) * B) + 1; bi = np.clip(((T[a] + T[b]) / 2 - lo) * B, 0, nb - 1).astype(int); ok = abs(dT) < .3; f = lambda v: gaussian_filter1d(np.bincount(bi[ok], (v * w)[ok], nb), 6 * B / 4); num, den = f(abs(g[:, 0])), f(k * dT); sg = np.sign(den.sum()); per = np.where(den * sg > 1e-9, num / np.maximum(den * sg, 1e-9), np.nan); per = np.clip(per, 0, np.nanquantile(per, .98)); per = np.where(np.isfinite(per), per, np.nanmedian(per)); cu = np.r_[0, np.cumsum(per) / B] * sg; u0 = np.interp(T, lo + np.arange(nb + 1) / B, cu); kv = np.sign(g[:, 1]); vz = (abs(g[:, 1]) * w).sum() / (kv * d[:, 0] * w).sum(); v0 = (z - np.median(z)) * vz; say(f"length a turn, cm: inner to outer {np.round(per[::max(1, nb // 8)] * C, 1)}; the whole {np.ptp(cu) * C / 100:.2f} m; height along the sheet over height {vz:.3f}")
            e = np.array([eu, ev]); STEPS = int(os.environ.get("STEPS", 110)), int(os.environ.get("STEPS2", 60))
            if FAST: M = Solver(x, a, b, w, e=e, nt=NT); say(f"levels of the solver: {M.lv}")
            else: Lw = coo_matrix((np.r_[-w, -w], (np.r_[a, b], np.r_[b, a])), (m, m)).tocsr(); D = -np.asarray(Lw.sum(1)).ravel(); S = [Lw + diags(D + v) for v in e]; M = list(TWO.map(lambda v: Multi(v, x), S)); S = [Par(v) for v in S]; say(f"levels of the solver {len(M[0].lv)}, last {M[0].n0}, fill {M[0].fill:.2f}, {M[0].rho}")
            X = np.stack([u0, v0], 1); H = X.copy()
        if q: H[:, 0] = X[:, 0]   # the length by turn count only starts the parts off: summed over a whole side of the scroll it would outpull the holds between them
        if FAST:
            del d, g; X, it, res = M(M.ask(x, E, H), X, 3e-5 * TOL, STEPS[q > 0]); say(f"  round {q}: {it} steps, left {res[0]:.1e} along, {res[1]:.1e} up"); N, (e5, e9) = M.turns(x, n, E, X, E if held is None else E0, None if q == rounds else .5 if held is None else held); say(f"  links off their own length and direction: median {e5:.3f}, 90 % {e9:.3f}")
            if q == rounds: break
            E = N; d = g = None; continue
        R = g * w[:, None]; rhs = np.stack([np.bincount(b, R[:, i], m) - np.bincount(a, R[:, i], m) for i in (0, 1)], 1) + e * H
        for i, (Y, it, res) in enumerate(list(TWO.map(lambda i: pcg(lambda v: S[i] @ v, rhs[:, i:i + 1], X[:, i:i + 1], M[i], 3e-5 * TOL, STEPS[q > 0]), (0, 1)))): X[:, i] = Y[:, 0]; say(f"  round {q} {'along' if i == 0 else 'up'}: {it} steps, left {res:.1e}")
        dU = X[b] - X[a]; err = np.linalg.norm(dU - g, axis=1) / np.maximum(np.linalg.norm(d, axis=1), 1); say(f"  links off their own length and direction: median {np.median(err):.3f}, 90 % {np.quantile(err, .9):.3f}")
        if q == rounds: break
        Mx = np.zeros((m, 2, 3)); wd = w / np.maximum(dot(d, d), 1)
        for i in (0, 1):
            for j in (0, 1, 2): t = wd * dU[:, i] * d[:, j]; Mx[:, i, j] = np.bincount(a, t, m) + np.bincount(b, t, m)
        cw = np.bincount(a, w, m) + np.bincount(b, w, m); Mx = Mx + (.5 if held is None else held) * (cw * .5)[:, None, None] * (E if held is None else E0); nn = np.einsum("ijk,ik->ij", Mx, n); Mx -= nn[:, :, None] * n[:, None, :]   # in the sheet's own plane, half held to the direction it had
        u, v = Mx[:, 0], Mx[:, 1]; p = np.cross(v, n); ang = unit(u + p); E = np.stack([ang, np.cross(n, ang)], 1)   # the turn in the plane that goes best with both
    return X, E, u0, v0
def gaps(x, n, T, part, w=.02):   # parts with the same count close to each other: one sheet on both sides of a gap. In cubes of 48 cells (and shifted by half): the nearest pair of each two parts
    def cubes(sh):
        out = []
        q = np.floor((x + sh) / 48).astype("i8"); q -= q.min(0); m = q.max(0) + 1; key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]; o = np.lexsort((T, key)); k, t, p = key[o], T[o], part[o]; ru = np.cumsum(np.r_[True, (k[1:] != k[:-1]) | (t[1:] - t[:-1] > .2)]) - 1   # runs of one cube and one count
        z = np.unique(ru * (part.max() + 1).astype("i8") + p); zr, zp = z // (part.max() + 1), z % (part.max() + 1); many = np.nonzero(np.bincount(zr) > 1)[0]; st = np.searchsorted(ru, many); en = np.searchsorted(ru, many, side="right")
        for a, b in zip(st, en):
            i = o[a:b]; pi = part[i]; u = np.unique(pi)
            for j in range(len(u) - 1):
                A, B = i[pi == u[j]], i[pi == u[j + 1]]; A, B = A[:200], B[:200]; d = np.linalg.norm(x[A][:, None] - x[B][None], axis=2); e = np.unravel_index(d.argmin(), d.shape); P, Q = A[e[0]], B[e[1]]; dd = x[Q] - x[P]
                if d[e] < 60 and dot(n[P:P + 1], n[Q:Q + 1])[0] > .5 and abs(n[P] @ dd) < .35 * d[e] + 3: out.append((P, Q))
        return out
    out = sum(TWO.map(cubes, (0, 24)), [])
    g = np.unique(np.array(out, "i8").reshape(-1, 2), axis=0); return g[:, 0], g[:, 1], np.full(len(g), w)
def farends(x, n, T, whole, w=.1, reach=280., dT=.15):   # what is still apart: two parts whose ends have the same count and lie up to 5 mm from each other: held at their nearest places, one in each .9 mm of height
    from scipy.spatial import cKDTree
    o = np.argsort(T); Ts = T[o]; sz = np.bincount(whole); lo, hi = np.full(len(sz), np.inf), np.full(len(sz), -np.inf); np.minimum.at(lo, whole, T); np.maximum.at(hi, whole, T); out = []; ps = o[np.argsort(whole[o], kind="stable")]; at = np.r_[0, np.cumsum(sz)]
    for u in np.argsort(sz):   # each part against all larger ones near its turns
        i = ps[at[u]:at[u + 1]]
        if len(i) < 20: continue
        i = i[::max(1, len(i) // 60000)]; tr = None; j = o[np.searchsorted(Ts, lo[u] - dT):np.searchsorted(Ts, hi[u] + dT)]; j = j[(sz[whole[j]] > sz[u]) | ((sz[whole[j]] == sz[u]) & (whole[j] > u))]
        if not len(j): continue
        b0, b1 = x[i].min(0) - reach, x[i].max(0) + reach; j = j[((x[j] > b0) & (x[j] < b1)).all(1)]
        if not len(j): continue
        j = j[::max(1, len(j) // 400000)]; k = reach / dT; tr = cKDTree(np.c_[x[i], T[i] * k]); d, q = tr.query(np.c_[x[j], T[j] * k], distance_upper_bound=reach, workers=NT); g = np.isfinite(d); j, q, d = j[g], i[q[g]], d[g]
        for v in np.unique(whole[j]):
            g = whole[j] == v; a, b, e = q[g], j[g], np.linalg.norm(x[q[g]] - x[j[g]], axis=1); g = e < 1.6 * e.min() + 20; a, b, e = a[g], b[g], e[g]; c = np.argsort(e); _, first = np.unique((x[a[c], 0] // 48).astype(int), return_index=True); out.append(np.stack([a[c][first], b[c][first]], 1))
    g = np.concatenate(out) if out else np.zeros((0, 2), "i8"); return g[:, 0], g[:, 1], np.full(len(g), w)
def loose(U, T, whole, x):   # parts nothing holds to the main one: set beside it by their turn count: its length by count where it has that count, beyond it by the length of its last turns
    sz = np.bincount(whole); m = sz.argmax(); g = whole == m; o = np.argsort(T[g]); t, u = T[g][o], U[g, 0][o]; n = max(1, len(t) // 20000); t, u = (np.array([np.median(q) for q in np.array_split(v, max(1, len(v) // n))]) for v in (t, u)); sg = np.sign(np.median(np.diff(u)[np.diff(t) > 0]) or 1); U = U.copy(); moved = []; ps = np.nonzero(~g)[0]; ps = ps[np.argsort(whole[ps], kind="stable")]; at = np.r_[0, np.cumsum(np.where(np.arange(len(sz)) == m, 0, sz))]
    for p in np.argsort(-sz):
        if p == m or not sz[p]: continue
        i = ps[at[p]:at[p + 1]]; tm = np.median(T[i]); want = np.interp(tm, t, u)
        for lo, hi, e in ((t[0], t[0] + 2, -1), (t[-1] - 2, t[-1], 1)):
            if (tm - (lo if e < 0 else hi)) * e > 0: q = (t >= lo) & (t <= hi); per = abs(np.interp(hi, t, u) - np.interp(lo, t, u)) / 2; want = np.interp(lo if e < 0 else hi, t, u) + sg * per * (tm - (lo if e < 0 else hi))
        moved.append(want - np.median(U[i, 0])); U[i, 0] += moved[-1]
    say(f"{len(moved)} loose parts, {(sz.sum() - sz[m]) / sz.sum():.4f} of the points, set by their turn count, moved up to {np.abs(moved).max() * C if moved else 0:.0f} cm"); return U
def fibres(A, O, hold):   # the fibres' direction in the scroll at each patch: the slant (fibreslant.py) in the picture O of an earlier layout A, turned back into space by that layout's own directions. Only from sure tiles on trusted ground, at patches the picture shows. hold: one stretch of 2 cm in four gives nothing, to be judged by
    Z = np.load(A); S = np.load(O + "-slant.npz"); t = open(O + ".txt").read().split(); h, w, O0, Q = int(t[0]), int(t[1]), np.array([float(t[2]), float(t[3])]), float(t[4]); B = int(S["B"]); st = B // 2; at = S["at"]; g = (S["sure"] > 6) & (S["trusted"] > .5); P = Q * C * 10; g &= (not hold) | ((at[:, 1] + st) * P // 20 % 4 != 3)
    if "LOT" in os.environ: g &= np.random.default_rng(int(os.environ["LOT"])).random(len(g)) > .02   # a fiftieth of the tiles left out by lot: how much of a comparison is chance (docs/wsm.md, "The test bed")? Never for a strip that is kept
    G = np.zeros((h // st + 1, w // st + 2), "c16"); W = np.zeros(G.shape); c = np.minimum(S["sure"][g], 20) / 20; i = (at[g, 0] // st, at[g, 1] // st); G[i] = c * np.exp(4j * np.radians(S["slant"][g])); W[i] = c; from scipy.ndimage import gaussian_filter as gf
    G = gf(G.real, 1) + 1j * gf(G.imag, 1); W = gf(W, 1); U = Z["U"]; p = np.floor((U - O0) / Q).astype("i8"); ok = (p >= 0).all(1) & (p[:, 0] < w) & (p[:, 1] < h); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); q = np.nonzero(ok)[0]; ok[q] = np.linalg.norm(X[p[q, 1], p[q, 0]] - Z["x"][q], axis=1) < 8
    j = np.clip(np.rint((p - st) / st).astype("i8"), 0, None); j = (np.minimum(j[:, 1], G.shape[0] - 1), np.minimum(j[:, 0], G.shape[1] - 1)); ok &= (W[j] > .12) & (abs(G[j]) > .7 * W[j]); s = np.angle(G[j]) / 4; F = np.cos(s)[:, None] * Z["E"][:, 0] + np.sin(s)[:, None] * Z["E"][:, 1]; say(f"fibres: {g.sum()} tiles, a direction at {np.mean(ok):.3f} of the points"); R = np.zeros((int(Z["at"][-1]), 3), "f4"); R[Z["node"][ok]] = F[ok]; return R, Z["at"], Z["slabs"]   # by patch
def graph(D, H, f, ks, area=.02):
    E, S, at, ne = J.joined(D, ks); N = at[-1]; c = np.fromfile(f, "i4"); assert len(c) == N; a, b = E["a"], E["b"]; be = (S >= 1024) & (S < 3072); up = (S >= 2048).astype("i4"); K = E["k"]; both = fill(len(a), lambda k: be[a[k]] & be[b[k]], t="?"); over = fill(len(a), lambda k: np.where(both[k], up[b[k]] - up[a[k]], 0), t="i4"); sg = J.sense(E, S, over); ok = fill(len(a), lambda k: (c[b[k]] - c[a[k]] == K[k]) & (K[k] == sg * over[k]), t="?"); x, v, fa, pa = (np.concatenate([(lambda q: np.concatenate([q, np.zeros((at[i + 1] - at[i] - len(q),) + q.shape[1:], q.dtype)]))(np.load(f"{D}/{k}.geo.npz")[e]) for i, k in enumerate(ks)]) for e in ("c", "v", "faces", "pap")); L = np.linalg.norm(v, axis=1); good = (fa >= 8) & (L > 6) & (L > .3 * fa / 1.8); g = fill(len(a), lambda k: good[a[k]] & good[b[k]], t="?"); o = both & (over != 0) & g; say(f"{o.sum()} links over the cut behind the centre, {E['w'][o & (K == sg * over)].sum() / max(E['w'][o].sum(), 1e-9):.3f} of their weight along the sheet (under .95: its two sides are told wrong); the count steps there by {sg}"); ok &= g; a, b, w = a[ok], b[ok], np.minimum(E["w"][ok], 32).astype("f8"); n = unit(v); g = fill(len(a), lambda k: (np.linalg.norm(x[a[k]] - x[b[k]], axis=1) < 40) & (dot(n[a[k]], n[b[k]]) > -.2), t="?"); a, b, w = a[g], b[g], w[g]
    l = parts(N, a, b); s = np.bincount(l, L * good) * C * C; keep = good & (s[l] >= area); node = np.nonzero(keep)[0]; r = np.full(N, -1, "i8"); r[node] = np.arange(len(node)); g = keep[a]; say(f"{N} patches, {good.sum()} with a good surface, {len(node)} in parts of {area} cm2 and over: {(L * keep).sum() * C * C:.0f} of {L.sum() * C * C:.0f} cm2 (slabs share a sixth); parts {np.sum(s >= area)}, of 5 cm2 and over {np.sum(s >= 5)}, largest {np.round(np.sort(s)[::-1][:5])}")
    th = S[node] / 4096.; th = np.where(th >= .5, th - 1, th); T = c[node] + sg * th; return node, x[node].astype("f8"), n[node].astype("f8"), r[a[g]], r[b[g]], w[g], T, np.unique(l[node], return_inverse=True)[1], at, sg
if __name__ == "__main__" and AV[1] == "dirs":   # laysheet.py dirs LAY.npz OUT J: J/K.fib.npy, the direction of the fibres along the strip at each patch of each slab of that layout (0: not known)
    R, at, ks = fibres(AV[2], AV[3], False); [np.save(f"{AV[4]}/{k}.fib.npy", R[at[i]:at[i + 1]].astype("f2")) for i, k in enumerate(ks)]
elif __name__ == "__main__":
    D, H, f, O = AV[1:5]; ks = sorted(map(int, AV[5:])); node, x, n, a, b, w, T, part, at, sg = graph(D, H, f, ks); fib = os.environ.get("FIB", "").split(); FL = float(os.environ.get("FL", 1)) if fib else None; F = None if not fib else (fibres(fib[0], fib[1], "HOLD" in os.environ)[0] if len(fib) > 1 else np.concatenate([np.load(f"{fib[0]}/{k}.fib.npy") for k in ks]))[node].astype("f8") * -sg; say(f"fibres known at {np.mean(np.any(F != 0, 1)):.3f} of the points") if fib else None; E = upright(x, n, a, b, w, .003 if not fib else .0003, F); ga, gb, gw = gaps(x, n, T, part); join = lambda: parts(len(x), np.r_[a, ga], np.r_[b, gb]); whole = join(); say(f"{len(ga)} holds over gaps, {whole.max() + 1} parts"); fa, fb, fw = farends(x, n, T, whole); ga, gb, gw = np.r_[ga, fa], np.r_[gb, fb], np.r_[gw, fw] * float(os.environ.get("GW", 1)); whole = join(); sz = np.sort(np.bincount(whole))[::-1]; say(f"{len(fa)} more between ends up to 5 mm apart: {len(sz)} parts, the largest have {np.round(sz[:5] / len(x), 3)} of the points"); U, E, u0, v0 = lay(x, n, E, np.r_[a, ga], np.r_[b, gb], np.r_[w, gw], T, x[:, 0], FL); U = loose(U, T, whole, x)
    if sg == 1: U, E, u0, v0 = -U, -E, -u0, -v0; say("wound the other way round: the strip turned by half a turn in its plane, so that column 0 is at the core as ever and rows by columns still points outwards; its rows go down the scan's z (the fibres' directions above are turned back for the same reason)")
    g = U[gb] - U[ga] - .5 * np.einsum("ijk,ik->ij", E[ga] + E[gb], x[gb] - x[ga]); say(f"holds over gaps off by, mm: median {np.median(np.linalg.norm(g, axis=1)) * C * 10:.2f}, 90 % {np.quantile(np.linalg.norm(g, axis=1), .9) * C * 10:.2f}"); np.savez(O + ".npz", node=node.astype("i4"), U=U.astype("f4"), E=E.astype("f4"), T=T.astype("f4"), part=part.astype("i4"), whole=whole.astype("i4"), at=np.array(at), slabs=np.array(ks), u0=u0.astype("f4"), x=x.astype("f4"), n=n.astype("f4"), a=a.astype("i4"), b=b.astype("i4"), w=w.astype("u1")); q = np.floor(U[:, 0] / 4000).astype(int); q -= q.min(); o = np.argsort(q, kind="stable"); md = np.array([np.median(v) for v in np.split(U[o, 1] - v0[o], np.nonzero(np.diff(q[o]))[0] + 1) if len(v) > 500]) * C; say(f"laid: {np.ptp(U[:, 0]) * C / 100:.2f} m x {np.ptp(U[:, 1]) * C:.2f} cm; the strip off its height, medians of 7.5 cm: spread {md.std():.2f} cm, most {abs(md - np.median(md)).max():.2f}")
