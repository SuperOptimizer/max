"""face.py: a laid strip brought on to its written face and closed over small holes (docs/fibre.md, 15). Rows and columns stay as they are.
face.py take NAME O            the published strip NAME (data/dense.tsv) as src/mend.c reads it: O.xyz.f4 (cells of 2 voxels), O.g.u8, O.txt, O.centre.txt; needs tools/scribble/pieces.py
face.py fill O OUT [JOBS]      gaps up to 3 mm wide closed for a trial: in turns about the scroll's own middle (radius, angle, height), each bent as little as its rims allow. OUT.xyz.f4, OUT.new.u8: 1 where a node was put, OUT.txt, OUT.g.u8 (5: put on trial; 2 once done has kept it). Only a trial: mend face then looks for papyrus there, and done keeps what found some
face.py spots O OUT [JOBS]     small places taken out, so that fill, mend face and done lay the ground on from their rims: marked ones (O.mark.u8 over 0) of under 900 nodes, and islands up to 3 mm wide that lie on a neighbour's sheet (O.rim.u8: where the turn's number steps by one). OUT.isl.u8: 1 where an island was, 2 a marked place; done puts back what nothing took the place of
face.py done O FACED OUT [FILL] the strip O after mend face (FACED; O is FILL's trial where one was made): nodes with no papyrus within 8 voxels of their place become a hole with a clean edge; ground that O.hop.u8 calls foretold only (bit 16) and that no face joins to followed ground gets grade 1. OUT.xyz.f4, OUT.g.u8, OUT.txt, OUT.moved.u8 (how far from the old place, 1/16 voxel, 254: further, 255: a new node), OUT.state.u8 (0 as it was, 1 moved, 2 put into a gap, 4 on another sheet than before)
face.py lay O MOVED FACED OUT [S [BACK]]  the last word after all moves from O: the move, not the strip, is laid smooth over S nodes (0: not at all), nodes with a face of their own in FACED.face.i2 leading; where it still tore, kinked or folded what was whole before, a little smoother round by round until it does not. BACK [H][W] u8: where it is not 0 the move is taken back (geocheck found there what it had not found before). All layers, counted from O
face.py steps O ..             how whole a strip is: the share of steps over 1.35 and under .5 of their flat length, the fold-overs (neighbouring quads that look opposite ways), nodes, gaps up to 3 mm in cm2"""
import os, sys, numpy as np, warnings
warnings.simplefilter("ignore"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
ST, RIM, HALF = 2048, 160, 20   # columns a piece, its rim, half the widest gap in nodes
def size(o): return tuple(int(v) for v in open(o + ".txt").read().split()[:2])
def m3(o, h, w, mode="r"): return np.memmap(o + ".xyz.f4", "f4", mode, shape=(h, w, 3))
def m1(o, e, h, w, mode="r"): return np.memmap(o + e, "u1", mode, shape=(h, w))
def head(o, h, w): open(o + ".txt", "w").write(f"{h} {w} 0 0 4.0\n")
def take(name, o):
    H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H + "/scribble", H, H + "/atlas"]; import pieces
    S = pieces.Strip(name); X = m3(o, S.h, S.w, "w+"); np.asarray(S.G).tofile(o + ".g.u8"); head(o, S.h, S.w); open(o + ".centre.txt", "wb").write(S.file("centre-line-z-y-x.txt", lambda: pieces.get(S.seg + "centre-line-z-y-x.txt")))
    for k in range(0, S.w, 4096): X[:, k:k + 4096] = S.block(k // 4096)
    print(name, S.h, S.w, "nodes %.3f" % np.isfinite(X[::7, ::7, 0]).mean())
def thin(M):
    """where a gap is at most 2 HALF nodes wide"""
    P = np.pad(M, HALF + 2, constant_values=True); d = ndi.distance_transform_edt(P); far = ndi.distance_transform_edt(d <= HALF) if (d > HALF).any() else np.full(P.shape, 1e9); q = np.s_[HALF + 2:-HALF - 2, HALF + 2:-HALF - 2]; return M & (far[q] > HALF + .5)
def closed(v, ok, T):
    """v [h][w][k] with the places T filled in, smooth: from coarse to fine, then until it settles"""
    def go(v, ok, lev, z):
        if lev and min(ok.shape) > 8 and not ok.all():
            h, w = [(n + 1) // 2 * 2 for n in ok.shape]; a = np.pad(np.where(ok[..., None], v, 0), ((0, h - v.shape[0]), (0, w - v.shape[1]), (0, 0))); b = np.pad(ok, ((0, h - ok.shape[0]), (0, w - ok.shape[1]))).astype("f8"); n = b.reshape(h // 2, 2, w // 2, 2).sum((1, 3)); c = a.reshape(h // 2, 2, w // 2, 2, -1).sum((1, 3)) / np.maximum(n, 1)[..., None]; c = go(c, n > 0, lev - 1, n == 0)
            y, x = np.meshgrid((np.arange(ok.shape[0]) - .5) / 2, (np.arange(ok.shape[1]) - .5) / 2, indexing="ij"); u = np.stack([ndi.map_coordinates(c[..., k], [y, x], order=1, mode="nearest") for k in range(c.shape[-1])], -1); v = np.where(ok[..., None], v, u)
        else: v = np.where(ok[..., None], v, np.nan_to_num(v))
        q = np.pad(v, ((1, 1), (1, 1), (0, 0)), mode="edge"); f, N = q.reshape(-1, q.shape[-1]), q.shape[1]; y, x = np.nonzero(z); i = (y + 1) * N + x + 1
        for _ in range(60): f[i] = (f[i + N] + f[i - N] + f[i + 1] + f[i - 1]) / 4; q[0], q[-1] = q[1], q[-2]; q[:, 0], q[:, -1] = q[:, 1], q[:, -2]
        return q[1:-1, 1:-1]
    return go(v, ok, 6, T)   # finest: only the gaps that count; one with whole rims reads nothing else
def frame(o):
    c = np.loadtxt(o + ".centre.txt"); return c[np.argsort(c[:, 0])]
def turns(x, c):
    """places (cells of 2 voxels) as radius, angle, height about the middle; the angle runs on along the columns"""
    v = 2 * x - .5; y, z = v[..., 1] - np.interp(v[..., 0], c[:, 0], c[:, 1]), v[..., 2] - np.interp(v[..., 0], c[:, 0], c[:, 2]); t = np.arctan2(y, z); d = np.diff(t[::4], axis=1); d = (d + np.pi) % (2 * np.pi) - np.pi; m = np.nanmedian(d, 0); m = np.where(np.isfinite(m), m, np.nanmedian(m) if np.isfinite(m).any() else 0); W = np.concatenate([[0], np.cumsum(m)]); r = t - W; b = np.angle(np.nanmean(np.exp(1j * r))); r = (r - b + np.pi) % (2 * np.pi) - np.pi; return np.stack([np.hypot(y, z), r, v[..., 0]], -1), W + b
def back(q, W, c):
    v0 = q[..., 2]; t = q[..., 1] + W; return (np.stack([v0, q[..., 0] * np.sin(t) + np.interp(v0, c[:, 0], c[:, 1]), q[..., 0] * np.cos(t) + np.interp(v0, c[:, 0], c[:, 2])], -1) + .5) / 2
def fillpart(a):
    o, out, h, w, a0 = a; lo, hi = max(a0 - RIM, 0), min(a0 + ST + RIM, w); b = min(a0 + ST, w); x = np.asarray(m3(o, h, w)[:, lo:hi]).astype("f8"); ok = np.isfinite(x[..., 0]); T = thin(~ok); y = x.copy()
    if T.any() and ok.any():
        c = frame(o); q, W = turns(x, c); f = closed(q, ok, T); n = back(f, W, c); y[T] = n[T]
    s = np.s_[:, a0 - lo:b - lo]; m3(out, h, w, "r+")[:, a0:b] = y[s]; m1(out, ".new.u8", h, w, "r+")[:, a0:b] = (T & np.isfinite(y[..., 0]))[s]; g = m1(o, ".g.u8", h, w)[:, a0:b].copy(); g[(T & np.isfinite(y[..., 0]))[s]] = 5; m1(out, ".g.u8", h, w, "r+")[:, a0:b] = g; return int(T[s].sum()), int((~ok)[s].sum())
def fill(o, out, jobs):
    h, w = size(o); m3(out, h, w, "w+"); m1(out, ".new.u8", h, w, "w+"); m1(out, ".g.u8", h, w, "w+"); head(out, h, w)
    with ProcessPoolExecutor(jobs) as e: r = np.array(list(e.map(fillpart, [(o, out, h, w, a) for a in range(0, w, ST)]))).sum(0)
    print("put on trial %.1f cm2 of %.1f cm2 without a node" % tuple(r * CM2))
CM2 = (8 * 9.362e-4) ** 2
def stepsof(x, ax): d = 2 * np.diff(x, axis=ax); return np.sqrt((d * d).sum(-1)) / 8
def lie(x):
    """the steps of a surface that are torn: over 1.5 or under .5 of their flat length, marked at both ends"""
    t = np.zeros(x.shape[:2], bool)
    for ax in (0, 1):
        u = stepsof(x, ax); bad = np.isfinite(u) & ((u > 1.5) | (u < .5)); q = [slice(None)] * 2; q[ax] = slice(None, -1); t[tuple(q)] |= bad; q[ax] = slice(1, None); t[tuple(q)] |= bad
    return t
def specks(m, n):
    """m without its pieces of fewer than n nodes"""
    L, _ = ndi.label(m); return m & (np.bincount(L.ravel())[L] >= n)
def offhops(x, n):
    """at every node the largest step along the normal n to a neighbour, in voxels"""
    o = np.zeros(x.shape[:2])
    for ax in (0, 1):
        d = np.nan_to_num(abs((2 * np.diff(x, axis=ax) * (n[:-1] if ax == 0 else n[:, :-1])).sum(-1))); q = [slice(None)] * 2; q[ax] = slice(None, -1); o[tuple(q)] = np.maximum(o[tuple(q)], d); q[ax] = slice(1, None); o[tuple(q)] = np.maximum(o[tuple(q)], d)
    return o
def bend(Y, X, c, r): u, v = (Y - c[0]) / r, (X - c[1]) / r; return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
def about(a, b, k, G, f):
    """what a hole on trial looks like: k its nodes in a window with 12 round it, a the strip there without them, b with them, G the grades, f mend face's words. Nodes; the share of the three rows round it that stands, that is known (grade over 1); how far the six rows round it lie off one bent sheet through them (nine tenths, voxels), how far the fill does at most; its largest step off the sheet to a neighbour, rims with it; the share of it that is torn; the share with papyrus"""
    have = np.isfinite(a[..., 0]); near = ndi.binary_dilation(k, iterations=3) & ~k; ring = ndi.binary_dilation(k, iterations=6) & ~k & have
    if ring.sum() < 20: return None
    Y, X = np.nonzero(ring); c = Y.mean(), X.mean(); r = max(k.shape) / 2; b0 = bend(Y, X, c, r); W = np.ones(len(Y)); P = a[ring]; yy, xx = np.mgrid[:k.shape[0], :k.shape[1]]
    for _ in range(6): M = np.linalg.lstsq(b0 * W[:, None], P * W[:, None], rcond=None)[0]; W = 1 / np.maximum(2 * np.linalg.norm(P - b0 @ M, axis=1), 1) ** .5
    S = bend(yy, xx, c, r) @ M; n = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); off = lambda v: abs(2 * ((v - S) * n).sum(-1))
    pap = (f[..., 2].astype("u2") >> 10) / 31.; return np.array([k.sum(), (near & have).sum() / near.sum(), (G[near] > 1).mean(), np.percentile(off(a)[ring], 90), np.nan_to_num(off(b)[k], nan=99).max(), offhops(b, n)[k | ndi.binary_dilation(k) & have].max(), lie(b)[k].mean(), (pap[k] > .4).mean()])
def fits(v):
    """whether what fills a hole stays: set on one lot of real holes' shapes, planted in whole ground and across steps to the neighbour's sheet, and read on a fresh one (docs/fibre.md, 15)"""
    n, near, _, ring, fill_, step, torn, pap = v; r, f, t = (3, 4, 3) if n <= 24 else (3.5, 5, 4) if n <= 150 else (5, 7, 4); return near >= .8 and ring <= r and fill_ <= f and step <= t and torn <= .1 and pap >= .7
def closable(y, z, F, G, put, left=None):
    """which of the gaps on trial (put) stay closed. y: the strip without them, z: with them, F: mend face's words on z. left: a list that gets a line for each that does not: middle row and column, first row, first column, the one after the last, height, nodes, then about's words (near, torn, ring, fill, step, papyrus)"""
    good = np.zeros(put.shape, bool); L, _ = ndi.label(put)
    for i, q in enumerate(ndi.find_objects(L)):
        if q[0].start < 1 or q[1].start < 1 or q[0].stop >= put.shape[0] or q[1].stop >= put.shape[1] or max(v.stop - v.start for v in q) > 70: continue
        q0 = q; q = tuple(slice(max(v.start - 12, 0), v.stop + 12) for v in q); k = L[q] == i + 1; v = about(y[q].astype("f8"), z[q].astype("f8"), k, G[q], F[q])
        if v is not None and fits(v): good[q] |= k
        elif v is not None and left is not None: r, c = np.nonzero(k); m = len(r) // 2; left.append((r[m] + q[0].start, c[m] + q[1].start, q0[0].start, q0[1].start, q0[1].stop, q0[0].stop - q0[0].start, v[0], v[1], v[6], v[3], v[4], v[5], v[7]))
    return good
def islands(x, rim, gap=2, half=20, least=12):
    """small pieces (up to 3 mm wide) that nothing holds to the ground round them, steps no papyrus takes or a step of the turn's number (rim) on all sides, and that lie 5 voxels and more off the smooth sheet that runs round them: they are on a neighbour's sheet. Where they are, with their rims, and how far off each lies"""
    ok = np.isfinite(x[..., 0]); W = rim > 0
    for ax in (0, 1):
        u = stepsof(x, ax); bad = np.isfinite(u) & ((u > 1.35) | (u < .5)); q = [slice(None)] * 2; q[ax] = slice(None, -1); W[tuple(q)] |= bad; q[ax] = slice(1, None); W[tuple(q)] |= bad
    B = np.ones((3, 3)); W = ndi.binary_dilation(W, B, iterations=gap) | ~ok; L, n = ndi.label(~W); size_ = np.bincount(L.ravel(), minlength=n + 1); o = np.zeros(ok.shape, bool); R = []
    for i, q in enumerate(ndi.find_objects(L), 1):
        a, b = (v.stop - v.start for v in q)
        if size_[i] < least or min(a, b) > 2 * half + 1 or max(a, b) > 120: continue
        p = tuple(slice(max(v.start - gap - 14, 0), v.stop + gap + 14) for v in q); k = L[p] == i
        if ndi.distance_transform_edt(np.pad(k, 1)).max() > half - gap: continue
        body = ndi.binary_dilation(k, B, iterations=gap + 1); ring = ndi.binary_dilation(body, iterations=10) & ~ndi.binary_dilation(body) & ~W[p] & (L[p] != i)
        if ring.sum() < 60: continue
        Y, X = np.nonzero(ring); c = Y.mean(), X.mean(); r = max(a, b) / 2 + 10; b0 = bend(Y, X, c, r); w = np.ones(len(Y)); P = x[p][ring]
        for _ in range(8): M = np.linalg.lstsq(b0 * w[:, None], P * w[:, None], rcond=None)[0]; w = 1 / np.maximum(2 * np.linalg.norm(P - b0 @ M, axis=1), 1) ** .5
        y, z = np.nonzero(k); m = np.cross(M[1], M[2]); m /= max(np.linalg.norm(m), 1e-9); off = np.median(2 * ((x[p][k] - bend(y, z, c, r) @ M) @ m)); round_ = len(np.unique((np.arctan2(Y - y.mean(), X - z.mean()) / 2 / np.pi % 1 * 12).astype(int)))
        if abs(off) >= 5 and round_ >= 10 and (2 * abs((P - b0 @ M) @ m) < 3).mean() > .6: o[p] |= body & ok[p]; R.append((q[0].start, q[1].start, a, b, int(size_[i]), float(off)))
    return o, R
def spotted(ok, mark, most=900):
    """small places (under `most` nodes, gaps in them counted) of ground that is not to be relied on, with other ground all round"""
    N = mark & ok | ~ok; L, n = ndi.label(N); a = np.bincount(L.ravel(), minlength=n + 1); has = np.bincount(L.ravel(), (mark & ok).ravel(), minlength=n + 1) > 0; good = (a < most) & has; good[0] = False; return ndi.binary_dilation(good[L] & ok, np.ones((3, 3))) & ok   # (and a row round it: the kink has two ends)
def spotpart(a):
    o, out, h, w, a0 = a; lo, hi = max(a0 - RIM, 0), min(a0 + ST + RIM, w); b = min(a0 + ST, w); s = np.s_[:, a0 - lo:b - lo]; x = np.asarray(m3(o, h, w)[:, lo:hi]).copy(); there = lambda e: np.asarray(m1(o, e, h, w)[:, lo:hi]) if os.path.exists(o + e) else np.zeros(x.shape[:2], "u1")
    m, R = islands(x.astype("f8"), there(".rim.u8")); k = spotted(np.isfinite(x[..., 0]), there(".mark.u8") > 0) & ~m; t = m | k; x[t] = np.nan; m3(out, h, w, "r+")[:, a0:b] = x[s]; m1(out, ".g.u8", h, w, "r+")[:, a0:b] = np.where(t, 0, there(".g.u8"))[s]; m1(out, ".isl.u8", h, w, "r+")[:, a0:b] = (m + 2 * k)[s]
    return sum(a0 <= v[1] + lo < b for v in R), int(m[s].sum()), int(k[s].sum())
def spots(o, out, jobs):
    h, w = size(o); m3(out, h, w, "w+"); [m1(out, e, h, w, "w+") for e in (".g.u8", ".isl.u8")]; head(out, h, w); open(out + ".was.txt", "w").write(os.path.abspath(o))
    with ProcessPoolExecutor(jobs) as e: r = np.array(list(e.map(spotpart, [(o, out, h, w, a) for a in range(0, w, ST)]))).sum(0)
    print("taken out for a trial: %d islands on a neighbour's sheet, up to 3 mm wide, %.1f cm2; small marked places %.1f cm2" % (r[0], r[1] * CM2, r[2] * CM2))
def donepart(a):
    o, fa, out, fi, h, w, a0 = a; R = 96; lo, hi = max(a0 - R, 0), min(a0 + ST + R, w); b = min(a0 + ST, w); s = np.s_[:, a0 - lo:b - lo]
    x, y = np.asarray(m3(o, h, w)[:, lo:hi]), np.asarray(m3(fa, h, w)[:, lo:hi]).copy(); F = np.asarray(np.memmap(fa + ".face.i2", "<i2", "r", shape=(h, w, 4))[:, lo:hi]); old = np.isfinite(x[..., 0]); G = m1(o, ".g.u8", h, w)[:, lo:hi].copy(); hop = m1(o, ".hop.u8", h, w)[:, lo:hi] if os.path.exists(o + ".hop.u8") else np.zeros_like(G)
    there = np.isfinite(y[..., 0]); near = (F[..., 2].astype("u2") >> 10) / 31.; soft = lambda v, k: ndi.gaussian_filter(np.where(there, v, 0).astype("f4"), k) / np.maximum(ndi.gaussian_filter(there.astype("f4"), k), 1e-3)
    air = there & (soft(near, 2) < AIRY); keep = there & ~air; keep = specks(ndi.binary_opening(np.pad(keep, 3, mode="edge"), DISC)[3:-3, 3:-3] & keep, 60); hole = there & ~keep; keep |= hole & ~specks(hole, 24)   # (clean edges: no thread, no crumb, no pinhole)
    # ground that was only foretold (hop bit 16) counts as followed where the scan shows a face that runs on from followed ground
    told = (hop & 16) > 0
    if told.any():
        ev = soft(np.clip(F[..., 1] / 1000., 0, 1), 1.5) > .55; run = keep & ~lie(y) & (ev | ~told); L, _ = ndi.label(run); sure = np.zeros(L.max() + 1, bool); sure[np.unique(L[run & ~told])] = True; sure[0] = False; G[told & keep & ~sure[L]] = 1
    new = np.zeros_like(keep)
    if fi: put = m1(fi, ".new.u8", h, w)[:, lo:hi] > 0; R_ = []; new = closable(np.where((there & ~put)[..., None], y, np.nan), y, F, np.where(put, 0, G), put, R_); R_ = np.array(R_, float).reshape(-1, 13); R_[:, [1, 3, 4]] += lo; np.save(f"{out}.holes.{a0:06d}.npy", R_[(R_[:, 1] >= a0) & (R_[:, 1] < b)]); keep &= new | ~put; keep |= new; G[new] = 2; old &= ~put
    if os.path.exists(o + ".was.txt"):   # what spots took out and nothing took the place of comes back as it was
        W = open(o + ".was.txt").read().strip(); ref = (m1(o, ".isl.u8", h, w)[:, lo:hi] > 0) & ~keep; u = np.asarray(m3(W, h, w)[:, lo:hi]); ref &= np.isfinite(u[..., 0]); y[ref] = u[ref]; G[ref] = m1(W, ".g.u8", h, w)[:, lo:hi][ref]; keep |= ref; old |= ref; F = F.copy(); F[ref] = 0
    y[~keep] = np.nan; G[~keep] = 0; mv = abs(F[..., 0]) / 64.; m = np.where(new & keep, 255, np.where(old & keep, np.minimum(np.rint(mv * 16), 254), 0)).astype("u1"); S = np.where(~keep, 0, np.where(new, 2, np.where(hop & 4, 4, np.where(mv >= .5, 1, 0)))).astype("u1")
    m3(out, h, w, "r+")[:, a0:b] = y[s]; m1(out, ".g.u8", h, w, "r+")[:, a0:b] = G[s]; m1(out, ".moved.u8", h, w, "r+")[:, a0:b] = m[s]; m1(out, ".state.u8", h, w, "r+")[:, a0:b] = S[s]
    return [int(v[s].sum()) for v in (old, keep, old & ~keep, new & keep, keep & (mv > 1), keep & (mv > 4), told & keep, told & keep & (G == 1))]
AIRY, DISC = .4, np.hypot(*np.mgrid[-2:3, -2:3]) < 2.3
def done(o, fa, out, fi="", jobs=6):
    h, w = size(o); m3(out, h, w, "w+"); [m1(out, e, h, w, "w+") for e in (".g.u8", ".moved.u8", ".state.u8")]; head(out, h, w)
    with ProcessPoolExecutor(jobs) as e: r = np.array(list(e.map(donepart, [(o, fa, out, fi, h, w, a) for a in range(0, w, ST)]))).sum(0) * CM2
    print("%.0f cm2 before, %.0f after; %.1f taken out, for there is no papyrus; gaps closed %.1f; moved more than a voxel %.1f, more than four %.1f; foretold only %.1f, of that not followed by a face %.1f" % tuple(r))
def steppart(a):
    o, h, w, a0 = a; b = min(a0 + ST + 1, w); x = np.asarray(m3(o, h, w)[:, a0:b]).astype("f8"); u = [stepsof(x, k) for k in (0, 1)]; u = [v[np.isfinite(v)] for v in u]; d, e = x[1:, :-1] - x[:-1, :-1], x[:-1, 1:] - x[:-1, :-1]; n = np.cross(e, d); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); f = [(p * q).sum(-1) for p, q in ((n[1:], n[:-1]), (n[:, 1:], n[:, :-1]))]
    M = ~np.isfinite(x[..., 0]); return [len(u[0]), (u[0] > 1.35).sum(), (u[0] < .5).sum(), len(u[1]), (u[1] > 1.35).sum(), (u[1] < .5).sum(), sum(np.isfinite(v).sum() for v in f), sum((v < 0).sum() for v in f), sum((v < .7).sum() for v in f), (~M).sum(), thin(M).sum(), (u[0] > 2).sum() + (u[1] > 2).sum()]
def steps(L, jobs=6):
    for o in L:
        h, w = size(o)
        with ProcessPoolExecutor(jobs) as e: r = np.array(list(e.map(steppart, [(o, h, w, a) for a in range(0, w, ST)])), float).sum(0)
        print("%-24s steps along the height over 1.35: %.4f, under .5: %.4f; along the rows %.4f, %.4f; over 2, both: %.4f | quads that turn over %.5f, by more than 45 degrees %.4f | nodes %.1f cm2, gaps up to 3 mm %.1f cm2" % (os.path.basename(o), r[1] / r[0], r[2] / r[0], r[4] / r[3], r[5] / r[3], r[11] / (r[0] + r[3]), r[7] / r[6], r[8] / r[6], r[9] * CM2, r[10] * CM2))
def faults(x):
    """what no papyrus does, at every node by itself: the worst stretch of its four steps (share of the flat length), its kink (how far it stands off the middle of its neighbours, voxels), the sharpest fold between the squares round it (1 - cosine), a zigzag (the least kink of three running to opposite sides)"""
    n = x.shape[:2]; S, K, C, Z = (np.zeros(n) for _ in range(4))
    for ax in (0, 1):
        q = lambda a, b: tuple(slice(a, b) if k == ax else slice(None) for k in (0, 1)); u = np.nan_to_num(abs(stepsof(x, ax) - 1)); S[q(None, -1)] = np.maximum(S[q(None, -1)], u); S[q(1, None)] = np.maximum(S[q(1, None)], u)
        v = np.nan_to_num(x[q(2, None)] - 2 * x[q(1, -1)] + x[q(None, -2)]); k = np.sqrt((v * v).sum(-1)); K[q(1, -1)] = np.maximum(K[q(1, -1)], k)
        z = np.where((v[q(1, None)] * v[q(None, -1)]).sum(-1) < 0, np.minimum(k[q(1, None)], k[q(None, -1)]), 0); z = np.minimum(z[q(1, None)], z[q(None, -1)]); t = Z[q(2, -2)]; np.maximum(t, z, out=t)   # three running, each to the other side
    m = np.cross(x[:-1, 1:] - x[:-1, :-1], x[1:, :-1] - x[:-1, :-1]); m /= np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)
    for ax in (0, 1):
        q = lambda a, b: tuple(slice(a, b) if k == ax else slice(None) for k in (0, 1)); f = np.nan_to_num(1 - (m[q(1, None)] * m[q(None, -1)]).sum(-1)); t = np.zeros(n)   # the fold lies on the edge the two squares share
        if ax == 0: t[1:-1, :-1] = f; t[1:-1, 1:] = np.maximum(t[1:-1, 1:], f)
        else: t[:-1, 1:-1] = f; t[1:, 1:-1] = np.maximum(t[1:, 1:-1], f)
        C = np.maximum(C, t)
    return S, K, C, Z
WRONG = (.45, 3., .5, 1.2), (.1, .5, .1, .3)   # from where on it counts, and by how much more than before the move
def even(d, w, s): return np.stack([ndi.gaussian_filter(np.where(w > 0, d[..., k] * w, 0), s) for k in range(3)], -1) / np.maximum(ndi.gaussian_filter(w, s), 1e-9)[..., None]   # the mean of the moves round each node, by their weight
LIB = os.environ.get("SETTLE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "settle.so")); ROUNDS = (1, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
def settle(x, y, d, has, there):
    """where the move d tore, kinked or folded what was whole before, it is laid smoother round by round until it does not: y, what is still worse, what was at first. In C where settle.so lies beside this file (tools/settle.c)"""
    x0 = np.where(there[..., None], x, np.nan)
    if os.path.exists(LIB):
        import ctypes; L = ctypes.CDLL(LIB); q = lambda a: ctypes.c_void_p(a.ctypes.data); h, w = (ctypes.c_int64(v) for v in there.shape); y, d, X = (np.ascontiguousarray(v, "f8").copy() for v in (y, d, x)); x0 = np.ascontiguousarray(x0); F0 = np.zeros((*there.shape, 4)); L.st_faults(h, w, q(x0), q(F0)); b, f = np.zeros((2, *there.shape), "u1"); c = [np.array(v, "f8") for v in (*WRONG, ROUNDS)]; u = [v.astype("u1") for v in (has, there)]
        assert L.st_settle(h, w, q(X), q(y), q(d), q(u[0]), q(u[1]), q(F0), q(c[0]), q(c[1]), q(c[2]), len(ROUNDS), q(b), q(f)) == 0, "settle"; return y, b > 0, f > 0
    F0 = faults(x0); n0 = None; y = y.copy()
    for sg in ROUNDS:
        bad = worse(y, F0, there); n0 = bad.copy() if n0 is None else n0
        if not bad.any(): break
        m = ndi.binary_dilation(bad, np.ones((3, 3))) & has; q = even(d, has * 1., sg); d[m] = q[m]; y[m] = x[m] + d[m]
    return y, worse(y, F0, there), n0
def laypart(a):
    o, y_, fa, out, sig, bk, h, w, a0 = a; R = 64; lo, hi = max(a0 - R, 0), min(a0 + ST + R, w); b = min(a0 + ST, w); s = np.s_[:, a0 - lo:b - lo]; x, y = [np.asarray(m3(v, h, w)[:, lo:hi]).astype("f8") for v in (o, y_)]; there = np.isfinite(y[..., 0]); has = there & np.isfinite(x[..., 0]); d = np.where(has[..., None], y - x, 0); y0 = y.copy()
    if sig:   # a node with a face of its own weighs up to thirty times one that was only carried along
        ev = np.asarray(np.memmap(fa + ".face.i2", "<i2", "r", shape=(h, w, 4))[:, lo:hi, 1]).astype("f8"); e = even(d, has * np.clip((ev - 60) / 240, .03, 1), sig); c = even(np.where(has[..., None], e - d, 0), has * 1., 2); y = np.where(has[..., None], x + e, y + np.where(there[..., None], c, 0)); d = np.where(has[..., None], e, 0)   # (a filled node follows what its neighbours did)
    if bk: k = np.clip(2 * ndi.gaussian_filter(ndi.binary_dilation(m1(bk, "", h, w)[:, lo:hi] > 0, np.ones((3, 3)), iterations=2).astype("f8"), 1.5), 0, 1); d *= 1 - k[..., None]; y = np.where(has[..., None], x + d, np.where((k > .5)[..., None], np.nan, y))   # (taken back to where it was; a node that was not there goes)
    y, bad, n0 = settle(x, y, d, has, there); y[bad & ~has] = np.nan; there = np.isfinite(y[..., 0]); mv = np.nan_to_num(np.sqrt(((y - x) ** 2).sum(-1)) * 2); ch = np.nan_to_num(np.sqrt(((y - y0) ** 2).sum(-1)) * 2)
    hop = m1(o, ".hop.u8", h, w)[:, lo:hi] if os.path.exists(o + ".hop.u8") else np.zeros(there.shape, "u1"); new = there & ~has; m3(out, h, w, "r+")[:, a0:b] = y[s]; m1(out, ".g.u8", h, w, "r+")[:, a0:b] = np.where(there, m1(y_, ".g.u8", h, w)[:, lo:hi], 0)[s]
    m1(out, ".moved.u8", h, w, "r+")[:, a0:b] = np.where(new, 255, np.where(there, np.minimum(np.rint(mv * 16), 254), 0))[s]; m1(out, ".state.u8", h, w, "r+")[:, a0:b] = np.where(~there, 0, np.where(new, 2, np.where(hop & 4, 4, mv >= .5)))[s]
    return [int(v[s].sum()) for v in (n0, bad & there, there & (mv > 1), there & (mv > 4), new, ch > 1)]
def worse(y, F0, there): return there & np.any([(p > t) & (p > q + e) for p, q, t, e in zip(faults(y), F0, *WRONG)], 0)
def lay(o, y, fa, out, sig=0, bk="", jobs=6):
    h, w = size(o); m3(out, h, w, "w+"); [m1(out, e, h, w, "w+") for e in (".g.u8", ".moved.u8", ".state.u8")]; head(out, h, w)
    with ProcessPoolExecutor(jobs) as e: r = np.array(list(e.map(laypart, [(o, y, fa, out, float(sig), bk, h, w, a) for a in range(0, w, ST)])), float).sum(0)
    print("nodes the move made worse than papyrus allows: %.1f cm2 before, %.1f after; moved in all by more than a voxel %.1f, more than four %.1f; new %.1f; more than a voxel off the face for smoothness %.1f" % tuple(r * CM2))
if __name__ == "__main__":
    a = sys.argv[1:]; J = int(os.environ.get("JOBS", 6))
    if a[0] == "take": take(*a[1:3])
    elif a[0] == "fill": fill(a[1], a[2], J)
    elif a[0] == "spots": spots(a[1], a[2], J)
    elif a[0] == "done": done(*a[1:4], *(a[4:5] or [""]), J)
    elif a[0] == "lay": lay(*a[1:5], *(a[5:7] or [0]), jobs=J)
    elif a[0] == "steps": steps(a[1:], J)
    else: raise SystemExit(__doc__)
