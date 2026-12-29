"""joinlines.py: the same question as joins.py, asked of a fibre net's level lines (docs/fibre.md, 14): do the lines before a column find partners behind it at their own heights?
  joinlines.py heights HL_DIR W OUT      HL_DIR/*.npy: a row a point, (line, row, column, voxels off the surface), W its columns -> OUT.h.npz: the lines' heights, a mean a mm
  joinlines.py name OUT                  q in four bands of height, the bar from made-up joins, each band's joins, do the bands agree: OUT.q.npy, OUT.json"""
import sys, glob, json, numpy as np
from concurrent.futures import ProcessPoolExecutor
W = 13; BANDS = [(100, 700), (760, 1360), (1420, 2020), (2080, 2680)]; NEAR, REACH, TOL, LEAST = 0, 3, .8, 12; WRONG = np.r_[np.arange(-60, -7, 4), np.arange(8, 61, 4)]
def heights(d, w, out):
    """a line's mean row in every window of 13 columns; a line that comes back after 3 mm and more is another"""
    A = np.concatenate([np.load(f) for f in sorted(glob.glob(d + "/*.npy"))]); A = A[np.lexsort((A[:, 2], A[:, 0]))]; new = np.r_[True, (np.diff(A[:, 0]) != 0) | (np.diff(A[:, 2]) > 40) | (abs(np.diff(A[:, 1])) > 12)]; run = np.cumsum(new) - 1; k = run * (1 << 20) + (A[:, 2] // W).astype("i8"); o = np.argsort(k, kind="stable"); k = k[o]; a = np.flatnonzero(np.r_[True, np.diff(k) != 0]); n = np.diff(np.r_[a, len(k)])
    r = np.add.reduceat(A[o, 1].astype("f8"), a) / n; j = k[a] % (1 << 20); run = k[a] >> 20; long_ = np.bincount(run)[run] >= 1; o = np.argsort(j[long_], kind="stable"); np.savez(out + ".h.npz", run=run[long_][o].astype("i4"), win=j[long_][o].astype("i4"), row=r[long_][o].astype("f4"), line=A[new, 0].astype("i4"), n=w // W); print(new.sum(), "runs", len(o), "heights")
class H:
    def __init__(s, out): z = np.load(out + ".h.npz"); s.run, s.win, s.row, s.n = z["run"], z["win"], z["row"], int(z["n"]); s.at = np.searchsorted(s.win, np.arange(s.n + 2))
    def side(s, j, sign):
        """the lines before (sign -1) or behind (1) the left edge of window j, carried on to it: rows, runs"""
        a, b = (j - REACH, j - NEAR) if sign < 0 else (j + NEAR, j + REACH); a, b = max(a, 0), min(b, s.n); q = slice(s.at[a], s.at[b]); run, x, y = s.run[q], s.win[q] + .5 - j, s.row[q]
        if not len(run): return np.zeros(0), run
        u, i = np.unique(run, return_inverse=True); n = np.bincount(i); mx, my = np.bincount(i, x) / n, np.bincount(i, y) / n; vx = np.bincount(i, (x - mx[i]) ** 2); sl = np.where(vx > 0, np.bincount(i, (x - mx[i]) * (y - my[i])) / np.maximum(vx, 1e-6), np.nan); m = np.nanmedian(sl) if np.isfinite(sl).any() else 0.; sl = np.where(np.isfinite(sl) & (n >= 3), sl, m); return my - np.clip(sl, m - .7, m + .7) * mx, u
def share(p, q, tol=TOL):
    if not len(p) or not len(q): return 0.
    q = np.sort(q); i = np.searchsorted(q, p); return float((np.minimum(abs(p - q[np.clip(i - 1, 0, len(q) - 1)]), abs(p - q[np.clip(i, 0, len(q) - 1)])) <= tol).mean())
def like(p, q, lo, hi):
    """the lines of one band, both ways; less the wrong heights' level, 1 for all. The other side is taken 60 rows beyond the band, so that a shift does not run out of lines"""
    a, b = p[(p >= lo) & (p < hi)], q[(q >= lo) & (q < hi)]; f = lambda o: (share(a, q + o) + share(b, p + o)) / 2; c = np.mean([f(o) for o in WRONG]); return (f(0) - c) / (1 - c)
def one(a):
    out, j0, j1 = a; h = H(out); g = np.random.default_rng(j0); Q = np.full((4, j1 - j0), np.nan); F = Q.copy(); N = np.zeros((4, j1 - j0), int)
    for j in range(j0, j1):
        p, q = h.side(j, -1)[0], h.side(j, 1)[0]
        for b, (lo, hi) in enumerate(BANDS):
            u, v = p[(p >= lo) & (p < hi)], q[(q >= lo) & (q < hi)]; N[b, j - j0] = min(len(u), len(v))
            if N[b, j - j0] < LEAST: continue
            Q[b, j - j0] = like(p, q, lo, hi); o = int(g.integers(200, 601)) * int(g.choice([-1, 1])); o = o if 0 <= lo + o and hi + o <= 2768 else -o
            if ((q >= lo + o) & (q < hi + o)).sum() >= LEAST: F[b, j - j0] = like(p, q - o, lo, hi)
    return j0, Q, F, N
def name(out, jobs=8):
    from joins import peaks
    n = H(out).n; T = [(out, a, min(a + 250, n)) for a in range(0, n, 250)]; Q = np.full((4, n), np.nan); F = Q.copy(); N = np.zeros((4, n), int); g = np.random.default_rng(14); J = {}; P = []
    with ProcessPoolExecutor(jobs) as e:
        for j, q, f, m in e.map(one, T): Q[:, j:j + q.shape[1]], F[:, j:j + q.shape[1]], N[:, j:j + q.shape[1]] = q, f, m
    np.savez(out + ".q.npz", q=Q, made=F, lines=N)
    for b in range(4):
        k = g.permutation(np.flatnonzero(np.isfinite(F[b])))[:400]; bar = float(np.quantile(F[b][k], .9)); p = peaks(Q[b], bar); P.append(p); J[f"band{b}"] = dict(rows=BANDS[b], spoken=round(float(np.isfinite(Q[b]).mean()), 3), bar=bar, made_up=np.quantile(F[b][k], (.05, .5, .95)).tolist(), q=np.nanquantile(Q[b], (.01, .05, .25, .5, .75, .95)).tolist(), under=round(float((Q[b] < bar).sum() / np.isfinite(Q[b]).sum()), 3), joins=len(p)); print(b, J[f"band{b}"])
    agree = lambda P, tol=5: sum(int((abs(np.array(P[a])[:, None] - np.array(P[b])[None]) <= tol).any(1).sum()) for a in range(4) for b in range(4) if a < b and len(P[a]) and len(P[b]))
    real = agree(P); D = np.array([agree([np.sort((np.array(p) + int(s)) % n) for p, s in zip(P, g.integers(30, 301, 4) * g.choice([-1, 1], 4))]) for _ in range(1000)]); J["agree"] = dict(real=real, by_chance=float(D.mean()), p99=float(np.quantile(D, .99)), above=float((D >= real).mean())); J["peaks"] = P; print(J["agree"]); json.dump(J, open(out + ".json", "w"))
if __name__ == "__main__":
    if sys.argv[1] == "heights": heights(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else: name(sys.argv[2])
