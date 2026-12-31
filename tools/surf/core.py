"""core: a centre line that lies inside the innermost turn, found from a laid strip itself. line(DIR, h) -> (centre z y x in voxels of the solved grid, figures).
For groups of rows the strip is a curve in a section; how often it goes round each cell (cells of 16 voxels) is counted by its crossings with four rays. The line is the way up the scroll through the cells it goes round most, with as little sideways motion as possible."""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
G = 8.; X = None; n = None
def field(rows):
    M = np.zeros(n, "f4"); zs = []
    for r in rows:
        p = np.asarray(X[r]); p = p[p[:, 0] == p[:, 0]]
        if len(p) < 500: continue
        zs.append(np.median(p[-max(200, len(p) // 12):, 0]) * 2 - .5); q = p[:, 1:] / G
        for ax in (0, 1):
            u, v = q[:, ax], q[:, 1 - ax]; a = np.floor(u).astype(int); d = np.diff(a); k = np.flatnonzero(d); m = np.abs(d[k]); i = np.repeat(k, m); s = np.sign(d[i]); o = np.arange(len(i)) - np.repeat(np.cumsum(m) - m, m)
            g = np.where(s > 0, a[i] + 1 + o, a[i] - o); f = (g - u[i]) / (u[i + 1] - u[i]); w = np.clip((v[i] + f * (v[i + 1] - v[i])).astype(int), 0, n[1 - ax] - 1); T = np.bincount(np.clip(g, 0, n[ax] - 1) * n[1 - ax] + w, s, n[ax] * n[1 - ax]).reshape(n[ax], n[1 - ax]).astype("f4")
            cs = np.cumsum(T, 1); W = ((cs[:, -1:] - cs) - cs) / 2; M += (W if ax == 0 else -W.T) / 2
    return (float(np.median(zs)), M / len(zs)) if zs else None
def line(D, c, keep=.75):
    """c: the line at hand, (z, y, x) in voxels. Gives it back where it is good enough, else the strip's own"""
    global X, n
    X = np.load(D + "/u.xyz.npy", mmap_mode="r"); R = X.shape[0]; P = np.asarray(X[::64, ::64]).reshape(-1, 3); P = P[P[:, 0] == P[:, 0]]; n = tuple(int(v / G) + 8 for v in P[:, 1:].max(0))
    with ProcessPoolExecutor(int(os.environ.get("NP", "8"))) as ex: L = [q for q in ex.map(field, [range(r, min(R, r + 24), 8) for r in range(0, R, 24)]) if q]
    L.sort(key=lambda q: q[0]); sg = np.sign(sum(float(M.flat[np.abs(M).argmax()]) for _, M in L)); L = [(z, M * sg) for z, M in L]; z = np.array([q[0] for q in L]); top = np.array([M.max() for _, M in L])
    at = lambda l: np.array([M[min(n[0] - 1, max(0, int(np.interp(q, l[:, 0], l[:, 1]) / 2 / G))), min(n[1] - 1, max(0, int(np.interp(q, l[:, 0], l[:, 2]) / 2 / G)))] for q, M in L])
    # cells near the most turns, the inner ones of them a little dearer; then the best way through
    C, V = [], []
    for (_, M), t in zip(L, top):
        i = np.argwhere(M > t - 2.5); v = M[i[:, 0], i[:, 1]].astype(float); k = M > t - .9; e = k.copy(); depth = np.zeros(n, "f4")
        for _ in range(12):
            depth += e; e = e & np.roll(e, 1, 0) & np.roll(e, -1, 0) & np.roll(e, 1, 1) & np.roll(e, -1, 1)
        v += .12 * depth[i[:, 0], i[:, 1]]
        if len(v) > 600: j = np.argsort(-v)[:600]; i, v = i[j], v[j]
        C.append(i.astype(float)); V.append(v)
    S, B = V[0], []
    for a in range(1, len(C)):
        d = np.sqrt(((C[a][:, None] - C[a - 1][None]) ** 2).sum(2)); q = S[None] - .25 * d; b = q.argmax(1); B.append(b); S = V[a] + q[np.arange(len(b)), b]
    k = int(S.argmax()); w = [k]
    for b in B[::-1]: k = int(b[k]); w.append(k)
    w = w[::-1]; p = np.array([C[a][k] for a, k in enumerate(w)]); own = np.column_stack([z, (p + .5) * 2 * G]); u, i = np.unique(own[:, 0].round(1), return_index=True); own = own[i]
    o, l = top - at(own), top - at(c); F = dict(own_missed=round(float(o.mean()), 2), line_missed=round(float(l.mean()), 2), line_bad=round(float((l > 1.5).mean()), 3), own_bad=round(float((o > 1.5).mean()), 3), most=round(float(np.percentile(top, 98)), 1))
    F["own"] = bool(l.mean() > keep or (l > 1.5).mean() > .04); return (own if F["own"] else c), F
if __name__ == "__main__":
    import time; t = time.time(); D = sys.argv[1]; c = np.loadtxt(D + "/centre.txt"); o, F = line(D, c); np.savetxt(D + "/own.txt", o, "%.1f"); print(F, round(time.time() - t), "s", len(o), "heights; steps sideways (voxels) median, most:", np.median(np.hypot(*np.diff(o[:, 1:], axis=0).T)), np.hypot(*np.diff(o[:, 1:], axis=0).T).max())
