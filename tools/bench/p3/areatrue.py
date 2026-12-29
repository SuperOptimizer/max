"""areatrue.py SEGMENTS...: folders of tifxyz turns: the area as meta.json gives it (points x 5 x 5 voxels: rows of z x columns of the median turn's arc) against the surface's own, two triangles a cell, with cells of 1, 4 and 10 points a side (row to row noise makes small cells too large; large ones cut corners).
Cells with an edge over 6 times its nominal length (a jump to another sheet) are left out of both. Also the length along the axis over the z extent, as rows.
Last the same cells of 4 before and after a Gaussian over the surface of 0.5 and 1 mm full width (how much is roughness); only cells whose surroundings are nine tenths there"""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
def one(d):
    X = np.stack([np.array(Image.open(f"{d}/{c}.tif")) for c in "xyz"], -1).astype("f4"); ok = X[..., 2] > 0; o = [ok.sum()]
    for s in (1, 4, 10):
        P = X[::s, ::s]; k = ok[::s, ::s]; a, b, c, e = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]; m = k[:-1, :-1] & k[:-1, 1:] & k[1:, :-1] & k[1:, 1:]; L = lambda u: np.sqrt((u * u).sum(-1)); lim = 6 * 20 * s; m &= (L(b - a) < lim) & (L(c - a) < lim) & (L(e - b) < lim) & (L(e - c) < lim)
        A = .5 * (L(np.cross(b - a, c - a)) + L(np.cross(e - b, e - c))); o += [m.sum() * (20. * s) ** 2, A[m].sum(), L(c - a)[m].sum(), m.sum() * 20. * s, L(b - a)[m].sum()]
    from scipy.ndimage import gaussian_filter as G
    for mm in (.5, 1.):
        sg = mm / .048 / 2.355; w = G(ok.astype("f4"), sg, mode="constant", truncate=3); C = X.copy(); C[~ok] = 0; F = np.stack([G(C[..., k], sg, mode="constant", truncate=3) for k in range(3)], -1) / np.maximum(w, 1e-3)[..., None]; k0 = (ok & (w > .9))[::4, ::4]; m = k0[:-1, :-1] & k0[:-1, 1:] & k0[1:, :-1] & k0[1:, 1:]; L = lambda u: np.sqrt((u * u).sum(-1)); r = []
        for Y in (X, F): P = Y[::4, ::4]; a, b, c, e = P[:-1, :-1], P[:-1, 1:], P[1:, :-1], P[1:, 1:]; m &= (L(b - a) < 480) & (L(c - a) < 480) & (L(e - b) < 480) & (L(e - c) < 480); r.append(.5 * (L(np.cross(b - a, c - a)) + L(np.cross(e - b, e - c))))
        o += [m.sum() * 80. ** 2, r[0][m].sum(), r[1][m].sum()]
    return o
if __name__ == "__main__":
    for R in sys.argv[1:]:
        T = sorted(f"{R}/{d}" for d in os.listdir(R) if os.path.exists(f"{R}/{d}/x.tif"))
        with ProcessPoolExecutor(int(os.environ.get("NP", 4))) as ex: Q = np.array(list(ex.map(one, T)), float)
        S = Q.sum(0); print(f"{os.path.basename(os.path.dirname(R + '/'))} {len(T)} turns, {S[0] * (5 * 9.6e-4) ** 2:.0f} cm2 as listed")
        for i, s in enumerate((1, 4, 10)): c = S[1 + 5 * i:6 + 5 * i]; print(f"  cells of {s:2d}: true / listed area {c[1] / c[0]:.3f}, along the axis {c[2] / c[3]:.3f}, round the scroll {c[4] / c[3]:.3f}, covers {c[0] / 400 / S[0]:.3f} of the points; by turn p10 / 50 / 90 {np.round(np.nanpercentile(Q[:, 2 + 5 * i] / Q[:, 1 + 5 * i], [10, 50, 90]), 2)}")
        for i, mm in enumerate((.5, 1.)): c = S[16 + 3 * i:19 + 3 * i]; print(f"  smoothed over {mm} mm, on {c[0] / 400 / S[0]:.3f} of the points: {c[1] / c[0]:.3f} before, {c[2] / c[0]:.3f} after")
