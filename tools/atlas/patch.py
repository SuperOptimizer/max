"""patch.py: a patch of ATLAS-30K: its vertices (tools/atlas/xyz.py's files), the surface carried on beyond its rim by a fit, and the CT in 17 layers of 9.362 um along the normal.
Grid: rows and columns are the corpus' own vertices, 2 voxels apart; a pixel is 9.362 um, pixel y = vertex row y / px (px = 2 um / 9.362), as in tools/teach/sheetrender.py. Layers run along the corpus' normal N (d_row x d_col in x y z): layer 8 on the mesh, layer 16 out on the +N side."""
import json, os, subprocess, sys, zlib
import numpy as np
from scipy import ndimage as ndi, sparse as sp
from scipy.sparse.linalg import splu
UMP = 9.362; D = 4   # the fit's nodes: every 4th vertex (8 voxels)
def dec(b, h, w): return np.cumsum(np.frombuffer(zlib.decompress(b), "u1").reshape(4, -1).T.copy().view("<i4").reshape(3, h, w), axis=2, dtype="i4")
class Store:
    """vertices of a patch by (file, row): z y x, nan where there is none"""
    def __init__(s, d): s.d = d; s.i = {}
    def __call__(s, f, r):
        if f not in s.i: s.i[f] = {int(a[0]): a[1:] for a in np.load(f"{s.d}/{f}.idx.npy")}
        o, h, w, n = map(int, s.i[f][r])
        with open(f"{s.d}/{f}.bin", "rb") as b: b.seek(o); q = dec(b.read(n), h, w)
        g = (q / 64.).astype(np.float32); g[:, q[0] < 0] = np.nan; return g[::-1].transpose(1, 2, 0)
def diff(n, k):
    c = {1: [-1, 1], 2: [1, -2, 1], 3: [-1, 3, -3, 1]}[k]; return sp.diags(np.array(c, float), range(k + 1), shape=(n - k, n))
def chunks(Z, c):
    """the pieces of c^3 that the places Z [n, 3] lie in, sorted: np.unique(Z // c, axis=0) without its sort of a million rows"""
    q = np.floor(Z / c).astype(np.int64); lo = q.min(0); n = q.max(0) - lo + 1; q -= lo; k = np.zeros(int(n.prod()), bool); k[(q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2]] = True; return np.argwhere(k.reshape(n)) + lo
def fit(g, m, l3=3., l2=.02):
    """the smoothest surface through the vertices, on nodes D vertices apart and m vertices (a multiple of D) beyond the grid on every side: [h, w, 3], node i at vertex i D - m. Least squares: vertices, third differences (they carry the bend on), a little of the second"""
    H, W = g.shape[:2]; h, w = (H - 1 + 2 * m + D - 1) // D + 1, (W - 1 + 2 * m + D - 1) // D + 1; i, j = np.nonzero(np.isfinite(g[::2, ::2, 0])); i *= 2; j *= 2; v = g[i, j].astype(np.float64); c = v.mean(0)
    y, x = (i + m) / D, (j + m) / D; a, b = np.minimum(y.astype(int), h - 2), np.minimum(x.astype(int), w - 2); fy, fx = y - a, x - b; k = np.arange(len(i))
    A = sp.csr_matrix((np.r_[(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx], (np.r_[k, k, k, k], np.r_[a * w + b, a * w + b + 1, (a + 1) * w + b, (a + 1) * w + b + 1])), (len(i), h * w))
    Iy, Ix = sp.identity(h), sp.identity(w); R = []
    for l, k_ in ((l3, 3), (l2, 2)): R += [l * sp.kron(diff(h, k_), Ix), l * sp.kron(Iy, diff(w, k_))]; R += [l * 3 ** .5 * sp.kron(diff(h, 2), diff(w, 1)), l * 3 ** .5 * sp.kron(diff(h, 1), diff(w, 2))] if k_ == 3 else [l * 2 ** .5 * sp.kron(diff(h, 1), diff(w, 1))]
    P = sum((r.T @ r for r in R), A.T @ A).tocsc(); s = splu(P).solve(A.T @ (v - c)); return (s.reshape(h, w, 3) + c), np.abs(A @ s + c - v).max(1)
def normals(s):
    """N of the corpus: d_row x d_col in x y z, given as z y x"""
    q = np.stack([ndi.gaussian_filter(s[..., k], 1.5, mode="nearest") for k in range(3)], -1); a, b = np.gradient(q, axis=0)[..., ::-1], np.gradient(q, axis=1)[..., ::-1]; n = np.cross(a, b)[..., ::-1]; return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
def tiles(n, T=384, S=192, rim=16):
    """where windows of T begin so that they cover n pixels and rim beyond, a multiple of 64 in all (Studio's grid): one in the middle, or several at most S apart"""
    L = max(T, -(-(n + 2 * rim) // 64) * 64); a = -((L - n) // 2); k = -(-(L - T) // S) + 1; return [int(round(a + (L - T) * i / max(k - 1, 1))) for i in range(k)]
class Patch:
    def __init__(s, g, um, bare=False, S=192, rim=16):
        s.um = um; s.px = 2 * um / UMP; H, W = g.shape[:2]; s.H, s.W = int(H * s.px), int(W * s.px); s.ty, s.tx = tiles(s.H, S=S, rim=rim), tiles(s.W, S=S, rim=rim); s.y0, s.x0, s.y1, s.x1 = s.ty[0], s.tx[0], s.ty[-1] + 384, s.tx[-1] + 384
        s.m = int(np.ceil(max(-s.y0, -s.x0, s.y1 - s.H, s.x1 - s.W) / s.px / D) + 2) * D; s.s, s.res = fit(g, s.m); s.n = normals(s.s); ok = np.isfinite(g[..., 0]).astype(np.float32); s.r = s.rest(g)
        y, x = np.meshgrid(np.arange(s.H) / s.px, np.arange(s.W) / s.px, indexing="ij"); s.ok = ndi.map_coordinates(ok, [y, x], order=1, mode="nearest") > .999   # the patch's own pixels (sheetrender's rule: all four vertices)
    def rest(s, g):
        """what the fit leaves of the vertices, smoothed over 2 of them, dying out over 6 beyond the rim: the corpus' own surface inside, the fit outside. A frame of 24 vertices"""
        H, W = g.shape[:2]; y, x = np.meshgrid(np.arange(H), np.arange(W), indexing="ij"); c = [(y + s.m) / D, (x + s.m) / D]; q = g - np.stack([ndi.map_coordinates(s.s[..., k], c, order=1, mode="nearest") for k in range(3)], -1); q = np.pad(q, ((24, 24), (24, 24), (0, 0)), constant_values=np.nan)
        k = np.isfinite(q[..., 0]); w = np.maximum(ndi.gaussian_filter(k.astype(np.float32), 2), 1e-3); q = np.stack([ndi.gaussian_filter(np.where(k, q[..., i], 0).astype(np.float32), 2) / w for i in range(3)], -1); d, i = ndi.distance_transform_edt(~k, return_indices=True); return q[tuple(i)] * np.exp(-d / 6)[..., None].astype(np.float32)
    def at(s, y, x):
        """place and normal at raster pixels"""
        c = [(np.asarray(y) / s.px + s.m) / D, (np.asarray(x) / s.px + s.m) / D]; f = lambda a: np.stack([ndi.map_coordinates(a[..., k], c, order=1, mode="nearest") for k in range(3)], -1); p, n = f(s.s), f(s.n); e = [np.asarray(y) / s.px + 24, np.asarray(x) / s.px + 24]; p = p + np.stack([ndi.map_coordinates(s.r[..., k], e, order=1, mode="constant") for k in range(3)], -1); return p, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    def places(s, far=26, rim=10):
        """points that need CT, for ct.py: far voxels to each side of the patch itself, rim voxels beyond it"""
        y, x = np.meshgrid(np.arange(s.y0, s.y1 + 4, 4), np.arange(s.x0, s.x1 + 4, 4), indexing="ij"); p, n = s.at(y, x); inside = np.zeros(y.shape, bool); a = (y >= 0) & (y < s.H) & (x >= 0) & (x < s.W); inside[a] = ndi.binary_dilation(s.ok, iterations=8)[y[a], x[a]]
        o = [p + n * t for t in np.arange(-rim, rim + .1, 5)]; q = [p[inside] + n[inside] * t for t in np.arange(-far, far + .1, 4)]; return np.concatenate([a.reshape(-1, 3) for a in o + q])
    def cut(s, exe, raw, L=8, R=24):
        """layers() by the program src/cut.c from the scan's plain pieces in the folder raw (ct.plain): the same arithmetic, a twentieth of the time"""
        z = json.load(open(raw + "/zarr.json")); yy, xx = np.nonzero(s.ok); k = np.arange(0, len(yy), 23); H, W = s.y1 - s.y0, s.x1 - s.x0
        a = np.array([z["chunk_grid"]["configuration"]["chunk_shape"][0], *z["shape"], *s.s.shape[:2], *s.r.shape[:2], H, W, s.y0, s.x0, L, len(k), R, 0], np.int32); b = np.array([s.px, s.m, D, 24, UMP / s.um], np.float64)
        q = subprocess.run([exe, raw], input=b"".join(v.tobytes() for v in (a, b, s.s.astype(np.float64), s.n.astype(np.float64), s.r.astype(np.float32), np.stack([yy[k], xx[k]], -1).astype(np.int32))), stdout=subprocess.PIPE, check=True).stdout; n = (2 * L + 1) * H * W
        return np.frombuffer(q, np.uint8, n).reshape(-1, H, W), np.frombuffer(q, np.float32, offset=n).reshape(2 * R + 1, -1)
    def layers(s, read, box=None):
        """u8 [17][y1 - y0][x1 - x0] and the mean CT of the patch at -24 .. 24 voxels along N"""
        y, x = np.meshgrid(np.arange(s.y0, s.y1), np.arange(s.x0, s.x1), indexing="ij"); p, n = s.at(y, x); r = 8 * UMP / s.um; t = np.arange(-24, 25.); yy, xx = np.nonzero(s.ok); k = np.arange(0, len(yy), 23); P, M = s.at(yy[k], xx[k])
        def cut(p, n, P, M):
            """layers and depth profile of places p and P, from one box of CT round them; a box over 4e8 voxels (a piece far from flat) is not read whole: None"""
            q = np.concatenate([(p + n * r).reshape(-1, 3), (p - n * r).reshape(-1, 3), P + M * 24, P - M * 24]); lo = np.floor(q.min(0)).astype(int) - 1; hi = np.ceil(q.max(0)).astype(int) + 2
            if np.prod((hi - lo).astype(float)) > 4e8: return None
            V = read(*map(int, lo), *map(int, hi - lo)); o = np.stack([np.rint(ndi.map_coordinates(V, np.moveaxis(p + n * (l * UMP / s.um) - lo, -1, 0), order=1, output=np.float32, mode="nearest")) for l in range(-8, 9)]).clip(0, 255).astype(np.uint8); return o, ndi.map_coordinates(V, (P[None] + M[None] * t[:, None, None] - lo).reshape(-1, 3).T, order=1, output=np.float32, mode="nearest").reshape(49, -1)
        if (w := cut(p, n, P, M)): return w
        o = np.zeros((17, *p.shape[:2]), np.uint8); f = np.zeros((49, len(P)), np.float32); ty, tx = yy[k] - s.y0, xx[k] - s.x0
        for a in range(0, p.shape[0], 128):
            for b in range(0, p.shape[1], 128):
                q = np.s_[a:a + 128, b:b + 128]; i = (ty // 128 == a // 128) & (tx // 128 == b // 128)
                if (w := cut(p[q], n[q], P[i], M[i])): o[(np.s_[:], *q)], f[:, i] = w
        return o, f
