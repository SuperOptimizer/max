"""fragshow.py SHEETS CT.zarr/LEVEL MAPS ORDERS.tsv VOL.zarr OUT.png UM SHEET,ROW,COL ...: a picture of a fragment's soft labels. Above, for each SHEET a window of 26 x 26 mm round ROW, COL (shares of the mesh; without them the window with the most ink; columns turned, as the sheet reads): the CT from the mesh to 5 voxels toward the written side, the
nets' mean outlined where it is over .485 (.5 after softmap.py) in red. Below, for each of them a section of the scan across the sheet (240 voxels square, three times enlarged) through the strongest ink in that window: the CT, and the same with VOL's labels on it, red ink (over .5), blue blank, nothing where unknown."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from numcodecs import Zstd
from scipy import ndimage as ndi
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from sheetrender import mesh, grid, UMP
from zr import read
S, CT, M, F, V, O, UM, *Q = sys.argv[1:]; UM = float(UM); OD = dict(l.split("\t")[:2] for l in open(F).read().split("\n")[1:] if l); top, bot = [], []
def lab(z, y, x, d, h, w):
    o = np.zeros((d, h, w), np.uint8)
    for a in range(z // 128, (z + d - 1) // 128 + 1):
        for b in range(y // 128, (y + h - 1) // 128 + 1):
            for c in range(x // 128, (x + w - 1) // 128 + 1):
                f = f"{V}/{a}.{b}.{c}"
                if not os.path.exists(f): continue
                t = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape((128,) * 3); k = [(max(p * 128, q), min(p * 128 + 128, q + n)) for p, q, n in ((a, z, d), (b, y, h), (c, x, w))]
                o[tuple(slice(u - q, v - q) for (u, v), q in zip(k, (z, y, x)))] = t[tuple(slice(u - p * 128, v - p * 128) for (u, v), p in zip(k, (a, b, c)))]
    return o
for q in Q:
    k, u, v = (q + ",,").split(",")[:3]; m = mesh(f"{S}/{k}"); st = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0]; px, n = grid(m, UM, st); z = np.load(f"{M}/{k}.npz"); s = "r" if OD[k] == "rev" else ""; side = -1 if s else 1
    p = (z["v3" + s].astype(np.float32) + z["v4" + s] + z["st" + s]) / 3; ok = z["st" + s] > 0; H, W = p.shape; r = int(13000 / UMP)
    if not u: g = ndi.uniform_filter(((ndi.uniform_filter(p, 5) > 1 + 254 * .485) & ok)[::8, ::8].astype(np.float32), 2 * r // 8, mode="constant"); a = np.unravel_index(np.argmax(g), g.shape); u, v = a[0] * 8 / H, a[1] * 8 / W
    y0 = int(np.clip(float(u) * H - r, 0, max(H - 2 * r, 0))); x0 = int(np.clip(float(v) * W - r, 0, max(W - 2 * r, 0))); w = np.s_[y0:y0 + 2 * r:3, x0:x0 + 2 * r:3]
    P = ndi.uniform_filter(p, 3)[w]; K = ok[w]; yy, xx = np.meshgrid(np.arange(*w[0].indices(H)) / px, np.arange(*w[1].indices(W)) / px, indexing="ij"); up = lambda a: np.stack([ndi.map_coordinates(np.nan_to_num(a[..., i]), [yy, xx], order=1) for i in range(3)], -1); X, N = up(m), up(n); K = K & (ndi.map_coordinates(np.isfinite(m[..., 0]).astype(np.float32), [yy, xx], order=1) > .999); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6); I = np.zeros(P.shape, np.float32)
    for i in range(0, P.shape[0], 48):
        for j in range(0, P.shape[1], 48):
            t = np.s_[i:i + 48, j:j + 48]; g = K[t]
            if not g.any(): continue
            c = X[t][g][None] + side * N[t][g][None] * np.arange(6)[:, None, None]; lo = np.maximum(np.floor(c.min((0, 1))).astype(int) - 1, 0); hi = np.ceil(c.max((0, 1))).astype(int) + 2; I[t][g] = ndi.map_coordinates(read(CT, *map(int, lo), *map(int, hi - lo)).astype(np.float32), (c - lo).reshape(-1, 3).T, order=1).reshape(6, -1).mean(0)
    a, b = np.percentile(I[K], [1, 99.5]); A = np.repeat((np.clip((I - a) / (b - a), 0, 1) * 215)[..., None], 3, 2).astype(np.uint8); e = (P > 1 + 254 * .485) & K; A[e & ~ndi.binary_erosion(e)] = (255, 40, 40); A = A[:, ::-1]; im = Image.fromarray(np.ascontiguousarray(A)); ImageDraw.Draw(im).text((4, 4), f"{k} {'reverse' if s else 'forward'}, 26 mm", fill=(90, 200, 255)); top.append(np.asarray(im))
    G = np.where(K, ndi.gaussian_filter(P, 4), 0); i, j = np.unravel_index(np.argmax(G), G.shape); c = np.round(X[i, j]).astype(int); o = [int(c[0]), max(int(c[1]) - 120, 0), max(int(c[2]) - 120, 0)]; C = read(CT, *o, 1, 240, 240)[0].astype(np.float32); L = lab(*o, 1, 240, 240)[0]; a, b = np.percentile(C[C > 0], [1, 99.7]) if (C > 0).any() else (0, 1)
    D = np.repeat((np.clip((C - a) / (b - a), 0, 1) * 225)[..., None], 3, 2); E = D.copy(); i1, b1 = L > 128, (L > 0) & (L != 2) & (L <= 128); E[i1] = .35 * E[i1] + .65 * np.array([255, 30, 30]); E[b1] = .6 * E[b1] + .4 * np.array([60, 120, 255]); T = np.hstack([D, np.full((240, 4, 3), 255), E]).astype(np.uint8); im = Image.fromarray(np.kron(T, np.ones((3, 3, 1), np.uint8))); ImageDraw.Draw(im).text((4, 4), f"{k} section at z {o[0]}, {240 * UM / 1000:.1f} mm", fill=(90, 200, 255)); bot.append(np.asarray(im))
def row(T): h = max(t.shape[0] for t in T); return np.hstack([np.pad(t, ((0, h - t.shape[0]), (0, 8), (0, 0)), constant_values=255) for t in T])
R = [row(top)] + [row(bot[i:i + 2]) for i in range(0, len(bot), 2)]; w = max(r.shape[1] for r in R); Image.fromarray(np.vstack([np.pad(r, ((0, 8), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in R])).save(O)
