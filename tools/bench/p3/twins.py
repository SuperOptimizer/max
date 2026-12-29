"""twins.py OUT LAY.npz DEEP3 DEEP6 [STEP]: is one sheet drawn twice in a laid sheet (docs/wsm.md, "Is one sheet drawn twice?")? Each tile's fine fibres against those one turn and two turns on at the nearest place in the scroll, against random places (floor) and against its own sheet read deeper (ceiling: DEEP3.ct.u8, DEEP6.ct.u8, surfmap.py scan with OFF=1.5 and 3, same map). OUT-twins.npz: each tile's place and figures"""
import sys, os, numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates
from scipy.spatial import cKDTree
from multiprocessing import Pool
O, L, D1, D2 = sys.argv[1:5]; N, S, M = 96, 8, 16; ST = int(sys.argv[5]) if len(sys.argv) > 5 else 96; h, w, u0, v0, Q = [f(v) for f, v in zip((int, int, float, float, float), open(O + ".txt").read().split())]
X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); I, J1, J2 = (np.memmap(f + ".ct.u8", "u1", "r", shape=(h, w)) for f in (O, D1, D2)); Z = np.load(L); U = (Z["U"] - [u0, v0]) / Q
P = np.asarray(X[S // 2::S, S // 2::S]); ok = np.isfinite(P[..., 0]); py, px = np.nonzero(ok); P = P[ok]; py, px = py * S + S // 2, px * S + S // 2; dd, near = cKDTree(U).query(np.stack([px, py], 1), workers=8); T = Z["T"][near]; tree = cKDTree(P); F = np.zeros((h // N + 2, w // N + 2))
def fine(a):   # fine fibres: mean and spread over filled ground only
    m = (a > 0).astype("f4"); a = a.astype("f4"); g = lambda q, s: gf(q, s) / np.maximum(gf(m, s), .05); b = (a - g(a, 6)) * m; sd = np.sqrt(np.maximum(g(b * b, 12), 4)); crack = (g(a, 2) - g(a, 12)) * m < -2 * np.sqrt(np.maximum(g(((a - g(a, 12)) * m) ** 2, 24), 4)) * .6; c = np.clip(gf(b, .8) / sd, -3, 3); m = m * ~crack; return c * m, m
def corr(a, ma, b, mb):   # a N x N, b (N + 2 M)^2: best over shifts, weighed by what both fill
    f = lambda q: np.fft.rfft2(q, (256, 256)); A, MA, A2 = (np.conj(f(q)) for q in (a, ma, a * a)); B, MB, B2 = f(b), f(mb), f(b * b); g = lambda q: np.fft.irfft2(q, (256, 256))[:2 * M + 1, :2 * M + 1]; n = g(MA * MB); r = g(A * B) / np.sqrt(np.maximum(g(A2 * MB) * g(MA * B2), 1e-3)); r[n < .5 * N * N] = -1; k = np.unravel_index(r.argmax(), r.shape); return r[k], k[0] - M, k[1] - M
def pick(q, i, lo, hi):   # places lo - hi turns on, nearest in the scroll, one for each of the tile's points i
    out = []
    for p in i:
        c = np.array(tree.query_ball_point(P[p], 34)); t = T[c] - T[p]; c = c[(t * q > lo) & (t * q < hi)]
        if len(c): d = np.linalg.norm(P[c] - P[p], axis=1); k = d.argmin(); out.append((p, c[k], d[k]))
    return out
def tile(a):
    y, x, seed = a; s = slice(y, y + N), slice(x, x + N); e = np.asarray(I[s]); r = {"y": y, "x": x}
    fa, ma = fine(np.asarray(I[max(y - 24, 0):y + N + 24, max(x - 24, 0):x + N + 24])); oy, ox = y - max(y - 24, 0), x - max(x - 24, 0); fa, ma = fa[oy:oy + N, ox:ox + N], ma[oy:oy + N, ox:ox + N]
    for n, D in (("deep1", J1), ("deep2", J2)): b = np.asarray(D[y - M:y + N + M, x - M:x + N + M]); r[n] = corr(fa, ma, *fine(b))[0] if b.shape == (N + 2 * M,) * 2 else np.nan
    i = np.nonzero((py >= y) & (py < y + N) & (px >= x) & (px < x + N))[0][::4]; r["T"] = np.median(T[i])
    for n, lo, hi in (("one", .6, 1.4), ("two", 1.6, 2.4)):
        c = pick(1, i, lo, hi); r[n] = r[n + "d"] = r[n + "y"] = r[n + "x"] = np.nan
        if len(c) < .6 * len(i): continue
        p, q, d = (np.array(v) for v in zip(*c)); r[n + "d"] = np.median(d); A = np.stack([py[p] - y, px[p] - x, np.ones(len(p))], 1); B = np.stack([py[q], px[q]], 1).astype("f8"); g = np.ones(len(p), bool)
        for _ in range(4): m = np.linalg.lstsq(A[g], B[g], rcond=None)[0]; e_ = np.linalg.norm(A @ m - B, axis=1); g = e_ < max(12, 1.5 * np.median(e_))
        if g.sum() < .5 * len(i) or abs(abs(np.linalg.det(m[:2])) - 1) > .35: continue
        yy, xx = np.mgrid[-M:N + M, -M:N + M]; by, bx = (m[0, k] * yy + m[1, k] * xx + m[2, k] for k in (0, 1)); y0, x0 = int(by.min()) - 2, int(bx.min()) - 2; y1, x1 = int(by.max()) + 3, int(bx.max()) + 3
        if y0 < 0 or x0 < 0 or y1 > h or x1 > w: continue
        b = np.asarray(I[y0:y1, x0:x1]); v = map_coordinates(b.astype("f4"), [by - y0, bx - x0], order=1); z = map_coordinates((b > 0).astype("f4"), [by - y0, bx - x0], order=1); v[z < .99] = 0; r[n] = corr(fa, ma, *fine(v))[0]; r[n + "y"], r[n + "x"] = by.mean(), bx.mean()
    rng = np.random.default_rng(seed); r["floor"] = []
    for k in rng.permutation(len(TL))[:12]:
        yb, xb = TL[k]
        if abs(xb - x) + abs(yb - y) < 3 * N or yb < M or xb < M: continue
        b = np.asarray(I[yb - M:yb + N + M, xb - M:xb + N + M])
        if b.shape == (N + 2 * M,) * 2: r["floor"].append(corr(fa, ma, *fine(b))[0])
        if len(r["floor"]) == 4: break
    r["floor"] = (r["floor"] + [np.nan] * 4)[:4]; return r
TL = [(y, x) for y in range(M, h - N - M, ST) for x in range(M, w - N - M, ST) if (np.asarray(I[y:y + N:4, x:x + N:4]) > 0).mean() > .9]
if __name__ == "__main__":
    pr = cKDTree(P); c = pr.query_pairs(3., output_type="ndarray"); far = np.hypot(px[c[:, 0]] - px[c[:, 1]], py[c[:, 0]] - py[c[:, 1]]) * Q * 2 * 9.362e-4 > 1; print(f"{len(TL)} tiles; points under 3 cells apart in the scroll and over 1 cm in the picture: {len(np.unique(c[far]))} of {len(P)} ({len(np.unique(c[far])) / len(P):.5f})", flush=True)
    with Pool(int(os.environ.get("NP", 16))) as p: R = p.map(tile, [(y, x, i) for i, (y, x) in enumerate(TL)], 8)
    A = {k: np.array([r[k] for r in R]) for k in R[0]}; np.savez(O + "-twins.npz", **A); fl = A["floor"][np.isfinite(A["floor"])]; top = np.quantile(fl, .999); f0, f1 = np.median(fl), np.nanmedian(A["deep1"]); q = lambda v: np.round(np.nanpercentile(v, [5, 50, 95]), 3)
    print(f"floor (random places) 5/50/95 %: {q(fl)}, 99.9 %: {top:.3f}; own sheet 1.5 cells deeper {q(A['deep1'])}, 3 cells {q(A['deep2'])}")
    for n in ("one", "two"):
        v = A[n]; g = np.isfinite(v); tw = g & (v > top) & (v > .5 * A["deep1"]); se = 1.25 * np.std(v[g]) / np.sqrt(max(g.sum(), 1)); print(f"{n} turn(s) on: {g.sum()} tiles, {np.nanmedian(A[n + 'd']):.1f} cells away (5 %: {np.nanpercentile(A[n + 'd'], 5):.1f}); correlation {q(v)}, median over the floor's {np.median(v[g]) - f0:+.4f} +- {se:.4f} = {(np.median(v[g]) - f0) / (f1 - f0):.3f} of the way to the ceiling; above the 99.9 % point {np.mean(v[g] > top):.4f}, twins {tw.sum() / max(g.sum(), 1):.4f}"); print("   strongest (cm along, cm up, r, distance):", [(round(A["x"][k] * Q * 2 * 9.362e-4, 1), round(A["y"][k] * Q * 2 * 9.362e-4, 1), round(float(v[k]), 2), round(float(A[n + "d"][k]), 1)) for k in np.argsort(np.where(g, -v, 9))[:6]])
