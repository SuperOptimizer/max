"""edge.py CT.zarr/LEVEL ZONE|CANVASDIR ...: the written face where HercuLabels measured none, read off the CT (labels3d.py --edge CT). A cell of 4 pixels takes the CT along the outward
normal, smoothed over 1.5 cells, and in it the greatest fall from papyrus to air within 3 voxels of what the cells around it (16 voxels, at most 50) have as their face: 15 grey levels or more, else the cell
stays unknown. So it carries a measured sheet on; it never starts one, and never jumps to a neighbour more than 3 voxels off.
Run by itself it is the check: at cells with a measured face, that face against the one found here from cells 12 voxels or more away."""
import os, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
T = np.arange(-9, 10); a_ = np.hypot(*np.mgrid[-12:13, -12:13]); K0 = np.exp(-.5 * (a_ / 4) ** 2) * (a_ <= 12.5); K1 = K0 * (a_ >= 3)
def around(g, K):
    k = np.isfinite(g); w = fftconvolve(k.astype(np.float32), K, mode="same"); v = fftconvolve(np.where(k, g, 0).astype(np.float32), K, mode="same"); return np.where(w > .3, v / np.maximum(w, .3), np.nan)
def fill(c, g, ct, hole=False):
    """g: the face as an offset along the outward normal, a cell of 4 pixels, nan unknown. Returns it with the cells found on the CT added; hole: only the found ones, at the known cells"""
    H, W = c.ink.shape; h, w = g.shape; m = (c.vou | c.ink); m = np.add.reduceat(np.add.reduceat(m[:h * 4, :w * 4].astype(np.int32), np.arange(0, min(H, h * 4), 4), 0), np.arange(0, min(W, w * 4), 4), 1) > 0
    M = np.zeros((h, w), bool); M[:m.shape[0], :m.shape[1]] = m[:h, :w]; pr = around(g, K1 if hole else K0); need = ndi.binary_dilation(M, iterations=4); y, x = np.mgrid[0:h, 0:w]; y, x = y * 4 + 1.5, x * 4 + 1.5; out = np.full((h, w), np.nan)
    n = c.normals()
    for i0 in range(0, h, 64):
        for j0 in range(0, w, 64):
            s = np.s_[max(i0 - 6, 0):min(i0 + 70, h), max(j0 - 6, 0):min(j0 + 70, w)]; inner = np.zeros((h, w), bool)[s]; inner[i0 - s[0].start:i0 - s[0].start + 64, j0 - s[1].start:j0 - s[1].start + 64] = True
            want = M[s] & inner & np.isfinite(pr[s]) & (np.isfinite(g[s]) if hole else ~np.isfinite(g[s]))
            if not want.any(): continue
            up = lambda a: np.stack([ndi.map_coordinates(a[..., k], [y[s] * c.s, x[s] * c.s], order=1, mode="nearest") for k in range(3)], -1)
            p, q = up(c.a), up(n) * c.side; b = np.where(np.isfinite(pr[s]), pr[s], 0); ok = need[s] & np.isfinite(p).all(-1) & (np.linalg.norm(q, axis=-1) > .5)
            if not ok.any(): continue
            p0 = p + q * b[..., None]; lo = np.floor(p0[ok].min(0)).astype(int) - 12; hi = np.ceil(p0[ok].max(0)).astype(int) + 13
            if np.prod((hi - lo).astype(float)) > 6e8 or (lo < 0).any(): continue
            V = read(ct, *map(int, lo), *map(int, hi - lo)); P = np.zeros((len(T), *ok.shape), np.float32)
            for e, t in enumerate(T): P[e][ok] = ndi.map_coordinates(V, (p0[ok] + q[ok] * float(t) - lo).T, order=1, output=np.float32)
            ww = np.maximum(ndi.gaussian_filter(ok.astype(np.float32), 1.5), 1e-3); P = np.stack([ndi.gaussian_filter(v, 1.5) / ww for v in P]) ; Q = P[:, want]
            f = np.full(Q.shape, -1e3); f[2:-2] = (Q[1:-3] + Q[:-4]) / 2 - (Q[3:-1] + Q[4:]) / 2; f[np.abs(T) > 3] = -1e3; b_ = f.argmax(0); k = np.arange(Q.shape[1]); l, o, r = f[b_ - 1, k], f[b_, k], f[b_ + 1, k]
            u = np.where((l > -999) & (r > -999) & (2 * o - l - r > 1e-3), .5 * (r - l) / np.maximum(2 * o - l - r, 1e-3), 0); v = b[want] + T[b_] + np.clip(u, -.5, .5); v[(o < 15) | (Q.min(0) <= 0)] = np.nan
            t_ = out[s]; t_[want] = v
    if hole: return out
    r = np.where(np.isfinite(g), g, out); near = around(r, K1); r[np.abs(r - near) > 2.5] = np.nan; return r   # a cell that jumps from those around it is a wrong edge
if __name__ == "__main__":
    import hlabels, labels3d
    for d in [d for z in sys.argv[2:] for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z]))]:
        c = hlabels.Canvas(d)
        if c.side not in (1, -1): continue
        g = labels3d.face(c, False) * c.side; o = fill(c, g, sys.argv[1], True); k = np.isfinite(o); e = np.abs(o - g)[k]; pr = np.abs(around(g, K1) - g)[k]; r = fill(c, g, sys.argv[1]); y, x = np.nonzero(c.ink); y2, x2 = np.nonzero(c.vou & ~c.ink)
        f = lambda a, y, x: np.isfinite(a[np.minimum(y // 4, a.shape[0] - 1), np.minimum(x // 4, a.shape[1] - 1)]).mean() if len(y) else np.nan
        print(c.zone, c.name[-40:], "known cells tried %d, found again within 1 voxel %.2f, 2 voxels %.2f (the cells around alone %.2f) | face known, ink %.2f -> %.2f, blank %.2f -> %.2f" % (k.sum(), (e <= 1).mean(), (e <= 2).mean(), (pr <= 2).mean(), f(g, y, x), f(r, y, x), f(g, y2, x2), f(r, y2, x2)), flush=True)
