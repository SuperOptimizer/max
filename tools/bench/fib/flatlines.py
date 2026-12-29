"""flatlines.py REPO DIR NAME C0 C1 [OUT]: lines out of atlas-fiber-2D's answer (flatnet.py: NAME) on a strip of any length; docs/fibre.md, 13
Its published tracer lays one straight axis through every patch of ridge that hangs together; on a strip of half a metre neighbours melt into one. Here a line is followed column by column: the ridge's place in a column goes on to the nearest one in the next (1.5 pixels, 35 degrees, each the other's nearest; up to three columns may be missing). Its thresholds, smoothing and strength are kept. Joins over breaks: its own rule (REPO's _link_candidates and _chains), a list of their own.
OUT.npz: P [n, 3] x, y, width (pixels of the picture the net was shown; a point every 8), off, strength, length; J [m, 4] line, end (0 left, 1 right), line, end; js [m, 3] score, distance, gap signal; good: 0 a line too weak alone, used by a join only; turn, mirror"""
import sys, numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
LOW, AREA, CUT, Q, PK, LEN, WID, EXT, GAP, LINK = .23, .24, .62, .48, .55, 42, 13, .1, 122., .29   # the weights file's own
def ridge(N, x0, x1):   # one node a column and ridge: x, y (to a fraction), angle, strength, ribbon, width
    W = N.shape[2]; a, b = max(0, x0 - 4), min(W, x1 + 4); c = np.array(N[0, :, a:b], "f4"); z = gaussian_filter(c, .8, truncate=2.5); r, g = np.array(N[1, :, a:b], "f4"), np.array(N[4, :, a:b], "f4"); u, m, d = z[:-2], z[1:-1], z[2:]; k = (m > u) & (m >= d) & (m >= LOW) & (r[1:-1] >= AREA) & (g[1:-1] < CUT); k[:, :x0 - a] = 0; k[:, x1 - a:] = 0; x, y = np.nonzero(k.T); t = np.array(N[3, :, a:b], "f4")[y + 1, x]; t = np.where(t > np.pi / 2, t - np.pi, t); s = abs(t) < np.pi / 4; x, y, t = x[s], y[s], t[s]; U, M, B = u[y, x], m[y, x], d[y, x]
    return np.stack([x + a, y + 1 + np.clip(.5 * (B - U) / np.maximum(2 * M - U - B, 1e-5), -.5, .5), t, M, r[y + 1, x], np.array(N[2, :, a:b], "f4")[y + 1, x]], 1)
def follow(V):   # V sorted by x, y -> for every node the next one (-1: none)
    n = len(V); nx = np.full(n, -1); pr = np.full(n, -1); H = 1e5; key = V[:, 0] * H + V[:, 1]
    for s in (1, 2, 3, 4):
        i = np.flatnonzero(nx < 0); free = np.flatnonzero(pr < 0)
        def best(i, J, sg):   # nearest free node s columns on
            w = V[i, 1] + sg * s * np.tan(V[i, 2]); kj = key[J]; t = (V[i, 0] + sg * s) * H + w; p = np.searchsorted(kj, t); c = np.stack([np.clip(p - 1, 0, len(J) - 1), np.clip(p, 0, len(J) - 1)]); e = abs(kj[c] - t); q = e.argmin(0); a = np.arange(len(i)); o = J[c[q, a]]; ok = (e[q, a] <= 1.5 + .3 * (s - 1)) & (abs(V[o, 2] - V[i, 2]) < .61) & (V[o, 0] == V[i, 0] + sg * s); return np.where(ok, o, -1)
        f = np.full(n, -1); b = np.full(n, -1); f[i] = best(i, free, 1); b[free] = best(free, i, -1); g = i[(f[i] >= 0)]; g = g[b[f[g]] == g]; nx[g] = f[g]; pr[f[g]] = g
    return nx, pr
def smooth(a, s):
    if len(a) < 3: return a
    o = min(len(a) - 1, int(np.ceil(s * 3))); return gaussian_filter1d(np.pad(a, o, mode="reflect", reflect_type="odd"), s)[o:-o]
def lines(V, H):   # [(points x y width every column, strength, peak)]
    nx, pr = follow(V); L = []; nl = nx.tolist()
    for i in np.flatnonzero((pr < 0) & (nx >= 0)).tolist():
        p = [i]
        while nl[p[-1]] >= 0: p.append(nl[p[-1]])
        if len(p) < 9: continue
        v = V[p]; x = np.arange(v[0, 0], v[-1, 0] + 1); y, st, w = (np.interp(x, v[:, 0], q) for q in (v[:, 1], .68 * v[:, 3] + .32 * v[:, 4], v[:, 5])); L.append((np.stack([x, np.clip(smooth(y, 12), 0, H - 1), smooth(w, 16)], 1), st))
    return L
class Seen:   # a field kept as bytes, read where a join looks
    def __init__(s, a): s.a, s.shape = a, a.shape
    def __getitem__(s, q): return np.array(s.a[q], "f4") / 255
if __name__ == "__main__":
    R, D, E, C0, C1 = sys.argv[1:6]; C0, C1 = int(C0), int(C1); h, w = np.load(D + "/ground.npz")["X"].shape[:2]; TURN, MIR = "t" in E, "m" in E; H, W = (w * 8, h * 8) if TURN else (h * 8, w * 8); O = np.memmap(f"{D}/seen{E}.u8", "u1", "r", shape=(2, H, W)); OUT = sys.argv[6] if len(sys.argv) > 6 else f"{D}/lines{E}"
    V = np.concatenate([np.load(f"{D}/nodes{E}-{k}.npy") for k in range(C0, C1, 512)]).astype("f8"); V = V[np.lexsort((V[:, 1], V[:, 0]))]; L = lines(V, H); sys.path.insert(0, R); from atlas_fiber import splines as S
    pool = []
    for p, st in L:
        ln = float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()); q = float(st.mean())
        if ln < 8 or q < Q - EXT or st.max() < PK - EXT or np.median(p[:, 2]) < WID: continue
        k = np.unique(np.r_[np.arange(0, len(p), 8), len(p) - 1]); pool.append(S.Span(p[k], q, ln, float(st.max())))
    if not pool: print(f"{E}: {len(V)} nodes, no line"); raise SystemExit
    good = np.array([s.strength >= Q and s.peak >= PK for s in pool]); F = {k: Seen(O[i]) if max(H, W) > 32766 else np.array(O[i], "f4") / 255 for k, i in (("center", 0), ("gap", 1))}
    pairs = [p for p in S._link_candidates(pool, F, GAP) if (good[p[1] // 2] and good[p[2] // 2]) or (p[0] >= .27 and p[4] >= .5)]; J = []; js = []; ch = [[] for _ in range(2 * len(pool))]
    for p in pairs: ch[p[1]].append(p); ch[p[2]].append(p)
    un = lambda k, p: ch[k][0] == p and (len(ch[k]) == 1 or ch[k][1][0] < p[0] * .78)
    for p in pairs:
        if p[0] >= LINK and un(p[1], p) and un(p[2], p): J.append([p[1] // 2, p[1] % 2, p[2] // 2, p[2] % 2]); js.append([p[0], p[3], p[4]])
    ln = np.array([s.length for s in pool]); g = good & (ln >= LEN); np.savez(OUT + ".npz", P=np.concatenate([s.points for s in pool]).astype("f4"), off=np.r_[0, np.cumsum([len(s.points) for s in pool])], strength=np.array([s.strength for s in pool]), length=ln, good=g, J=np.array(J).reshape(-1, 4), js=np.array(js).reshape(-1, 3), turn=TURN, mirror=MIR); a = (C1 - C0) * h * (8 * .009362 / 10) ** 2; so = np.sort(ln[g]) * .009362
    print(f"{E}: {len(V)} nodes, {g.sum()} lines, {so.sum() / 10 / a:.2f} cm a cm2; length middle {np.median(so):.2f} mm, by way {so[np.searchsorted(np.cumsum(so), so.sum() / 2)]:.2f}, longest {so[-3:].round(1)}; {len(J)} joins")
