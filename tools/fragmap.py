"""fragmap.py FRAGDIR [PPM_URL]: the exposed surface of a DLS fragment (EduceLab: result.obj, mask.png, inklabels.png, ir.png on one canvas of 3.24 um) as a map: per STEP-th canvas pixel (3: 9.72 um) the
place in the scan (z y x, voxels of 3.24 um) and the outward normal, off the textured mesh, so that the 2 to 6 GB result.ppm need not be fetched. With PPM_URL a few of its rows are read and compared.
Writes FRAGDIR/surf.npz: p, n (float32 h w 3), mask, ink (share of the cell's pixels), area in cm2 printed."""
import os, subprocess, sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; STEP = 3; UM = 3.24
def obj(f):
    v, n, t, F = [], [], [], []
    for l in open(f):
        a = l.split()
        if not a: continue
        if a[0] == "v": v.append(a[1:4])
        elif a[0] == "vn": n.append(a[1:4])
        elif a[0] == "vt": t.append(a[1:3])
        elif a[0] == "f": F.append([[int(x) - 1 for x in s.split("/")] for s in a[1:4]])
    return *(np.array(x, np.float64) for x in (v, n, t)), np.array(F)
def raster(d, flip=True):
    v, n, t, F = obj(d + "/result.obj"); W, H = Image.open(d + "/inklabels.png").size; h, w = H // STEP, W // STEP; out = np.full((h, w, 6), np.nan, np.float32)
    uv = np.stack([t[:, 0] * (W - 1), (1 - t[:, 1] if flip else t[:, 1]) * (H - 1)], 1); g = (uv - (STEP - 1) / 2) / STEP
    for f in F:
        a, b, c = g[f[:, 1]]; D = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(D) < 1e-9: continue
        lo = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c) - 1e-6), 0).astype(int); hi = np.minimum(np.floor(np.maximum(np.maximum(a, b), c) + 1e-6), (w - 1, h - 1)).astype(int)
        if (hi < lo).any(): continue
        x, y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1)); l1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / D; l2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / D; l0 = 1 - l1 - l2
        k = (l0 > -1e-4) & (l1 > -1e-4) & (l2 > -1e-4); A = np.concatenate([v[f[:, 0]], n[f[:, 2]]], 1); out[y[k], x[k]] = l0[k, None] * A[0] + l1[k, None] * A[1] + l2[k, None] * A[2]
    return out, W, H
def cells(f, h, w): a = np.asarray(Image.open(f).convert("L"))[:h * STEP, :w * STEP] > 127; return a.reshape(h, STEP, w, STEP).mean((1, 3), dtype=np.float32)
if __name__ == "__main__":
    d = sys.argv[1]; o, W, H = raster(d); h, w = o.shape[:2]; p, n = o[..., 2::-1], o[..., 5:2:-1]; n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    m, i = cells(d + "/mask.png", h, w), cells(d + "/inklabels.png", h, w); q = np.isfinite(p[..., 0]); sc = [np.nanmedian(np.linalg.norm(np.diff(p, axis=k), axis=-1)) / STEP for k in (0, 1)]
    print(d, "canvas", W, H, "cells on the mesh %.2f, of the mask %.3f" % (q.mean(), q[m > .5].mean()), "voxels per pixel %.3f %.3f" % tuple(sc), "mask %.2f ink %.2f cm2" % tuple((a.sum() * (STEP * UM * 1e-4) ** 2 for a in (m, i * (m > .5)))), "ir", Image.open(d + "/ir.png").size)
    np.savez(d + "/surf.npz", p=p, n=n, mask=m, ink=i)
    if len(sys.argv) > 2:
        rd = lambda a, b: subprocess.run(["curl", "-sfL", "-r", "%d-%d" % (a, b - 1), sys.argv[2]], capture_output=True, check=True).stdout
        hd = rd(0, 400); e = hd.index(b"<>\n") + 3; kv = dict(l.split(": ") for l in hd[:e - 4].decode().split("\n") if ": " in l); PW, PH = int(kv["width"]), int(kv["height"]); print("ppm", kv)
        for y in (h // 4, h // 2, 3 * h // 4):
            r = np.frombuffer(rd(e + (y * STEP + 1) * PW * 48, e + (y * STEP + 2) * PW * 48), np.float64).reshape(PW, 6)[1::STEP][:w]; k = (r != 0).any(1) & q[y][:len(r)]; k[np.nonzero(k)[0]] = True
            dd = np.linalg.norm(r[k][:, 2::-1] - p[y][:len(r)][k], axis=1); print(" row", y * STEP + 1, "cells", k.sum(), "distance ppm to ours, voxels of 3.24 um: median %.3f 99%% %.3f" % tuple(np.percentile(dd, [50, 99])), "normals agree %.3f" % (r[k][:, 5:2:-1] * n[y][:len(r)][k]).sum(1).mean())
