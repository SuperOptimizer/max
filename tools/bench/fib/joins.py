"""joins.py: where one sheet of papyrus ends and the next begins on a laid strip (docs/fibre.md, 14). The level fibres of the written side stop there from top to bottom; across a crack they go on.
  joins.py read MAP OUT [JOBS]    MAP.ct.npy, .g.npy, .two.npy, .air.npy (readmap.py of a published strip): the likeness of the fibre heights over 3 to 8 mm, OUT.r.npz
  joins.py name OUT               the bar from made-up joins, each band's joins, do the bands agree: OUT.json
A window is 1 mm (13 columns); column of window i: 13 i. Grey alone; no net, no line, no winding"""
import sys, os, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
W, BL, HP = 13, 100, 15; BANDS = [(100, 700), (760, 1360), (1420, 2020), (2080, 2680)]; DS = range(3, 9); WRONG = (-36, -30, -24, -18, -12, 12, 18, 24, 30, 36); FAR = (200, 600)
BLOCKS = [(b, a) for b, (lo, hi) in enumerate(BANDS) for a in range(lo, hi, BL)]
def corr(p, m, q, n):
    """correlation of rows, along the last axis, where both are known; nan under half"""
    k = m & n; c = k.sum(-1); c1 = np.maximum(c, 1); p, q = np.where(k, p, 0), np.where(k, q, 0); a, b = p.sum(-1) / c1, q.sum(-1) / c1; s = (p * q).sum(-1) / c1 - a * b; v = ((p * p).sum(-1) / c1 - a * a) * ((q * q).sum(-1) / c1 - b * b)
    return np.where(c >= BL / 2, s / np.sqrt(np.maximum(v, 1e-6)), np.nan)
def at(P, M, r, i):
    """profiles of windows i at (fractional) rows r [.., BL]"""
    f = np.floor(r).astype(int); t = (r - f).astype("f4"); ok = (f >= 0) & (f + 1 < P.shape[0]); f = np.clip(f, 0, P.shape[0] - 2); return P[f, i] * (1 - t) + P[f + 1, i] * t, ok & M[f, i] & M[f + 1, i]
def part(a):
    """windows i0 .. i1: r at the right height, at wrong ones and at a far one (a made-up join), for every block and distance"""
    F, i0, i1, seed = a; L = {k: np.load(f"{F}.{k}.npy", mmap_mode="r") for k in ("ct", "g", "two", "air") if os.path.exists(f"{F}.{k}.npy")}; h, w = L["ct"].shape; n = w // W; j0, j1 = max(i0 - 16, 0), min(i1 + 24, n); s = np.s_[:, j0 * W:j1 * W]
    g = np.asarray(L["ct"][s]).astype("f4"); V = (np.asarray(L["g"][s]) >= 2) & (g >= 61)
    for k in ("two", "air"):
        if k in L: V &= np.asarray(L[k][s]) == 0
    from scipy.ndimage import uniform_filter1d as uf
    g = np.where(V, g, 0); q = uf(V.astype("f4"), HP, 0); g = np.where(V & (q > .5), g - uf(g, HP, 0) / np.maximum(q, 1e-3), 0).astype("f4"); m = j1 - j0; N = len(BLOCKS); S = np.zeros((h, m), "f4")
    for turn in range(2):   # the windows' profiles, first straight, then along the fibres
        P = np.zeros((h, m), "f4"); C = np.zeros((h, m), "f4"); R = np.arange(h)[:, None] + S * 0
        for k in range(W):
            r = R + S * (k - W // 2) / W; f = np.clip(np.floor(r).astype(int), 0, h - 2); t = r - f; c = np.arange(m)[None] * W + k; v = V[f, c] & V[f + 1, c]; P += np.where(v, g[f, c] * (1 - t) + g[f + 1, c] * t, 0); C += v
        M = C >= W / 2; P = np.where(M, P / np.maximum(C, 1), 0).astype("f4")
        if turn: break
        rows = np.array([x for _, x in BLOCKS])[:, None, None] + np.arange(BL); i = np.arange(m - 2)[None, :, None]; p, u = at(P, M, np.broadcast_to(rows, (N, m - 2, BL)), i); G = np.full((N, m - 2, 13), np.nan, "f4")
        for e in range(-6, 7): G[:, :, e + 6] = corr(p, u, *at(P, M, rows + e, i + 2))
        k = np.isfinite(G); G = np.where(k, G, 0); k = k.astype("f4"); G, k = (uf(uf(x, 10, 1), 3, 0) for x in (G, k)); G /= np.maximum(k, 1e-3); b = G.argmax(2).clip(1, 11); I, J = np.indices(b.shape); l, c, r = G[I, J, b - 1], G[I, J, b], G[I, J, b + 1]; o = (b - 6 + np.clip((l - r) / np.minimum(2 * (l - 2 * c + r), -1e-3), -.5, .5)) / 2; o = np.where(k[:, :, 0] > .2, o, 0)
        sl = np.concatenate([o[:, :1], o, o[:, -1:]], 1).astype("f4")   # rows per window
        x = np.array([a + BL / 2 for _, a in BLOCKS]); S = np.stack([np.interp(np.arange(h), x, sl[:, j]) for j in range(m)], 1).astype("f4")
    cum = np.concatenate([np.zeros((N, 1)), np.cumsum(sl, 1)], 1); I = np.arange(i0, i1) - j0; O = np.full((3, len(DS), N, len(I)), np.nan, "f4"); g_ = np.random.default_rng(seed); far = (g_.integers(*FAR, (N, len(I))) * g_.choice([-1, 1], (N, len(I))))
    base = np.array([x for _, x in BLOCKS])[:, None, None] + np.arange(BL); far = np.where(base[:, :, 0] + far < 0, abs(far), np.where(base[:, :, 0] + far + BL >= h, -abs(far), far)); p, u = at(P, M, np.broadcast_to(base, (N, len(I), BL)), I[None, :, None])
    for y, d in enumerate(DS):
        K = I + d; ok = K < m; K = np.minimum(K, m - 1); D = (cum[:, K] - cum[:, I])[:, :, None]
        best = lambda o: np.where(ok, np.fmax.reduce([corr(p, u, *at(P, M, base + D + o + e, K[None, :, None])) for e in (-1, 0, 1)]), np.nan)
        O[0, y] = best(0); w_ = np.stack([best(o) for o in WRONG]); O[1, y] = np.where(np.isfinite(w_).sum(0) >= 5, np.nanmean(np.where(np.isfinite(w_).any(0), w_, 0), 0), np.nan); O[2, y] = best(far[:, :, None])
    return i0, O, sl[:, I]
def read(F, out, jobs):
    n = np.load(F + ".ct.npy", mmap_mode="r").shape[1] // W; T = [(F, a, min(a + 400, n), a) for a in range(0, n, 400)]; A = np.full((3, len(DS), len(BLOCKS), n), np.nan, "f4"); S = np.zeros((len(BLOCKS), n), "f4")
    with ProcessPoolExecutor(jobs) as e:
        for i, o, s in e.map(part, T): A[:, :, :, i:i + o.shape[3]] = o; S[:, i:i + o.shape[3]] = s; print(i, flush=True)
    np.savez_compressed(out + ".r.npz", r=A, slant=S)
def bands(r, wr):
    """a block's r less the wrong heights' level, over a band's blocks: [band, distance, window]"""
    x = r - wr; B = np.array([b for b, _ in BLOCKS]); return np.stack([np.where(np.isfinite(x[:, B == b]).sum(1) >= 3, np.nanmean(np.where(np.isfinite(x[:, B == b]).any(1, keepdims=True), x[:, B == b], 0), 1), np.nan) for b in range(len(BANDS))])
def ratio(X, Z):
    """q at the left edge of every window: pairs of Z over the column against pairs of X beside it. X, Z [distance, window]; also the one-sided r and its error"""
    n = X.shape[1]; q = np.full(n, np.nan); one = np.full(n, np.nan); err = np.full(n, np.nan)
    for j in range(13, n - 13):
        t = b = 0.; ok = 0; al = []
        for y, d in enumerate(DS):
            c = Z[y, j + 1 - d:j - 1]; c = c[np.isfinite(c)]; s = np.r_[X[y, j - 13:j - 1 - d], X[y, j + 1:j + 13 - d]]; s = s[np.isfinite(s)]; w = d - 2
            if len(c) and len(s) >= 4: t += w * c.mean(); b += w * s.mean(); ok += w; al.append(s - s.mean())
        L, R = np.isfinite(X[:, j - 13:j - 4]).mean(), np.isfinite(X[:, j + 1:j + 10]).mean()
        if ok < 14 or min(L, R) < .3: continue
        al = np.concatenate(al); one[j] = b / ok; err[j] = al.std() / np.sqrt(6)
        if b / ok > 3 * err[j] and b / ok > .02: q[j] = t / b
    return q, one, err
def peaks(q, bar, gap=10):
    L = []; o = np.argsort(np.where(np.isfinite(q), q, 9))
    for j in o:
        if not q[j] < bar: break
        if all(abs(j - k) >= gap for k in L): L.append(int(j))
    return sorted(L)
def name(out):
    Z = np.load(out + ".r.npz"); r = Z["r"]; X = bands(r[0], r[1]); Y = bands(r[2], r[1]); n = X.shape[2]; g = np.random.default_rng(14); J = {}; P = []; Q = []
    for b in range(len(BANDS)):
        q, one, err = ratio(X[b], X[b]); f, _, _ = ratio(X[b], Y[b]); k = np.flatnonzero(np.isfinite(f)); k = g.permutation(k)[:400]; bar = float(np.quantile(f[k], .9)); p = peaks(q, bar); P.append(p); Q.append(q)
        J[f"band{b}"] = dict(rows=BANDS[b], spoken=int(np.isfinite(q).sum()), of=n, one_sided=float(np.nanmedian(one)), bar=bar, made_up=[float(v) for v in np.quantile(f[k], (.05, .5, .95))], q=[float(v) for v in np.nanquantile(q, (.01, .05, .25, .5, .75, .95))], joins=len(p)); print(b, J[f"band{b}"])
    np.save(out + ".q.npy", np.stack(Q)); J["peaks"] = P
    def agree(P, tol=5): return sum(int((abs(np.array(P[a])[:, None] - np.array(P[b])[None]) <= tol).any(1).sum()) for a in range(4) for b in range(4) if a < b and len(P[a]) and len(P[b]))
    real = agree(P); D = np.array([agree([np.sort((np.array(p) + int(s)) % n) for p, s in zip(P, g.integers(30, 301, 4) * g.choice([-1, 1], 4))]) for _ in range(1000)]); J["agree"] = dict(real=real, by_chance=float(D.mean()), p99=float(np.quantile(D, .99)), above=float((D >= real).mean())); print(J["agree"]); json.dump(J, open(out + ".json", "w"))
if __name__ == "__main__":
    if sys.argv[1] == "read": read(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    else: name(sys.argv[2])
