"""sheetrender.py SHEETS CT.zarr/LEVEL UM OUT [NAME ...] [--jobs N (6)]: the CT along the normals of our own sheets (sheetsget.py), at 9.362 um a pixel and a layer, the scale the 9 um nets were trained at: OUT/NAME.npy
u8 [17][H][W], layer 8 on the mesh, layers along n = d_row x d_col (zyx), a pixel y being mesh row y / px; 0 where there is no mesh. Read straight from the volcomp shards (tools/zr.py). Prints cm2 and seconds."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from zr import read
UMP = 9.362
def mesh(d): a = np.stack([tifffile.imread(f"{d}/{c}.tif") for c in "zyx"], -1).astype(np.float32); a[(a < 0).any(-1)] = np.nan; return a
def grid(a, um, step):
    """pixels a node, the smoothed normals"""
    ok = np.isfinite(a[..., 0]); w = np.maximum(ndi.gaussian_filter(ok.astype(np.float32), 1.6), .02)[..., None]; g = np.stack([ndi.gaussian_filter(np.nan_to_num(a[..., k]), 1.6) for k in range(3)], -1) / w
    n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)); return step * um / UMP, n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
def tile(t):
    ct, a, n, px, y0, y1, x0, x1, i0, j0, s = t; y, x = np.meshgrid(np.arange(y0, y1) / px - i0, np.arange(x0, x1) / px - j0, indexing="ij"); up = lambda v: np.stack([ndi.map_coordinates(v[..., k], [y, x], order=1, mode="nearest") for k in range(3)], -1)
    p, m = up(a), up(n); m /= np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9); ok = np.isfinite(p[..., 0]); o = np.zeros((17, *ok.shape), np.uint8)
    if not ok.any(): return o
    q = p[ok][None] + m[ok][None] * (np.arange(-8, 9.) * s)[:, None, None]; lo = np.floor(q.min((0, 1))).astype(int) - 1; hi = np.ceil(q.max((0, 1))).astype(int) + 2; V = read(ct, *map(int, lo), *map(int, hi - lo)); o[:, ok] = np.clip(np.rint(ndi.map_coordinates(V, (q - lo).reshape(-1, 3).T, order=1, output=np.float32, mode="nearest")), 0, 255).reshape(17, -1); return o
def main():
    a = sys.argv[1:]; J = 6
    if "--jobs" in a: i = a.index("--jobs"); J = int(a[i + 1]); del a[i:i + 2]
    S, ct, um, O = a[0], a[1], float(a[2]), a[3]; N = a[4:] or [l.split("\t")[0] for l in open(S + "/sheets.tsv").read().split("\n")[1:] if l]; os.makedirs(O, exist_ok=True); Q = 384
    with ProcessPoolExecutor(J) as e:
        for k in N:
            if os.path.exists(f"{O}/{k}.npy"): continue
            t = time.time(); m = mesh(f"{S}/{k}"); step = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0]; px, n = grid(m, um, step); H, W = int(m.shape[0] * px), int(m.shape[1] * px); T = []; ok = np.isfinite(m[..., 0])
            for y in range(0, H, Q):
                for x in range(0, W, Q):
                    y1, x1 = min(y + Q, H), min(x + Q, W); i0, i1, j0, j1 = int(y / px), min(int(y1 / px) + 2, len(m)), int(x / px), min(int(x1 / px) + 2, m.shape[1])
                    if ok[i0:i1, j0:j1].any(): T.append((ct, m[i0:i1, j0:j1], n[i0:i1, j0:j1], px, y, y1, x, x1, i0, j0, UMP / um))
            o = np.zeros((17, H, W), np.uint8)
            for u, r in zip(T, e.map(tile, T)): o[:, u[4]:u[5], u[6]:u[7]] = r
            np.save(f"{O}/{k}.tmp.npy", o); os.replace(f"{O}/{k}.tmp.npy", f"{O}/{k}.npy"); print(k, H, W, "%.1f cm2, %.0f s" % ((o[8] > 0).sum() * (UMP * 1e-4) ** 2, time.time() - t), flush=True)
if __name__ == "__main__": main()
