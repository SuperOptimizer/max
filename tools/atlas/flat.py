"""flat.py: maps on our raster (tools/atlas/patch.py: vertex rows and columns times px) onto the corpus' own flat picture of a patch, and back. Pixel (x, y) of the picture is the place u width = x, v height = y, as in the corpus' own example."""
import numpy as np
from scipy import ndimage as ndi
def lay(uv, tri, W, H):
    """for every pixel of the flat picture the vertex row and column that lie there: float32 [2, H, W], nan outside the corpus' triangles"""
    h, w = uv.shape[1:]; o = np.full((2, H * W), np.nan, np.float32); i, j = np.meshgrid(np.arange(h - 1), np.arange(w - 1), indexing="ij"); g = np.stack(np.meshgrid(np.arange(h), np.arange(w), indexing="ij")).astype(np.float64)
    for bit, c in ((1, ((0, 0), (1, 0), (0, 1))), (2, ((0, 1), (1, 0), (1, 1)))):
        k = (tri & bit) > 0; I, J = i[k], j[k]; P = [uv[:, I + a, J + b] for a, b in c]; G = [g[:, I + a, J + b] for a, b in c]; d, e = P[1] - P[0], P[2] - P[0]; det = d[0] * e[1] - d[1] * e[0]; lo = np.ceil(np.minimum(np.minimum(*P[:2]), P[2])).astype(int); hi = np.floor(np.maximum(np.maximum(*P[:2]), P[2])).astype(int); n = (hi - lo).max(1) + 1 if len(I) else (0, 0); good = np.abs(det) > 1e-7
        for a in range(max(0, n[1])):
            for b in range(max(0, n[0])):
                x, y = lo[0] + b, lo[1] + a; s = ((x - P[0][0]) * e[1] - (y - P[0][1]) * e[0]) / np.where(good, det, 1); t = ((y - P[0][1]) * d[0] - (x - P[0][0]) * d[1]) / np.where(good, det, 1); q = good & (np.minimum(np.minimum(s, t), 1 - s - t) >= -1e-8) & (x >= 0) & (y >= 0) & (x < W) & (y < H); v = (1 - s - t) * G[0] + s * G[1] + t * G[2]; o[:, (y * W + x)[q]] = v[:, q]
    return o.reshape(2, H, W)
def view(uv, tri):
    """+1 when the flat picture shows the patch as one sees it from the +n side, -1 when from the other (right-handed scans). Rows x columns of the grid are seen from +n when columns run left and rows down ..., see docs/labels.md"""
    d = np.diff(uv, axis=2)[:, :-1]; e = np.diff(uv, axis=1)[:, :, :-1]; k = (tri & 1) > 0; return int(np.sign(np.median((d[0] * e[1] - d[1] * e[0])[k])))
def pick(m, rc, px, order=1):
    """raster map m at the flat pixels: float32, 0 outside"""
    k = np.isfinite(rc[0]); o = np.zeros(rc.shape[1:], np.float32); o[k] = ndi.map_coordinates(m, [rc[0][k] * px, rc[1][k] * px], order=order, output=np.float32, mode="nearest"); return o
