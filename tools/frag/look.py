"""look.py CRS CT/0 UW OUT z=Z[,Y0,X0,H,W[,zoom]] | x=X[,...] | k=K ...: crossings of stk cross drawn on the CT, a colour a layer number (whole numbers of ten in white); k=K: one layer's map: height less its smooth
trend, and band"""
import sys, json, subprocess, os, numpy as np
from PIL import Image
def crs(f):
    h = open(f, "rb"); _, z0, nz, nx, d = h.readline().split(); z0, nz, nx = int(z0), int(nz), int(nx); off = np.fromfile(h, np.int64, nz * nx + 1); n = off[-1]
    return z0, nz, nx, off, np.fromfile(h, np.float32, n), np.fromfile(h, np.int16, n), np.fromfile(h, np.uint8, n), np.fromfile(h, np.uint8, n)
def box(uw, z, *b): f = f"/tmp/look{os.getpid()}.u8"; subprocess.run([uw, "box", z, *map(str, b), f], check=True, stdout=subprocess.DEVNULL); v = np.fromfile(f, np.uint8).reshape(b[3:]); os.remove(f); return v
PAL = np.array([(255, 60, 60), (60, 200, 60), (90, 130, 255), (255, 200, 0), (0, 220, 220), (255, 90, 255), (255, 140, 40), (160, 255, 90), (180, 140, 255), (255, 255, 255)], np.uint8)
if __name__ == "__main__":
    z0, nz, nx, off, y, k, b, r = crs(sys.argv[1]); ct, uw, out = sys.argv[2:5]; sh = json.load(open(ct + "/zarr.json"))["shape"]
    for i, j in enumerate(sys.argv[5:]):
        c, v = j.split("="); q = list(map(int, v.split(",")))
        if c in "zx":
            Z = q[0]; s = q[5] if len(q) > 5 else 1
            if c == "z": row = (Z - z0) // 4; cols = np.arange(nx) + row * nx; L = nx * 4
            else: cols = np.arange(nz) * nx + Z // 4; L = nz * 4
            e = [(off[t], off[t + 1]) for t in cols]; Y0, X0, HH, WW = q[1:5] if len(q) > 4 else (int(min(y[a:b_].min() for a, b_ in e if b_ > a)) - 40, 0, 0, L)
            if not HH: HH = int(max(y[a:b_].max() for a, b_ in e if b_ > a)) + 40 - Y0
            im = (box(uw, ct, Z, Y0, X0, 1, HH, WW)[0] if c == "z" else box(uw, ct, z0 + X0, Y0, Z, WW, HH, 1)[:, :, 0].T); im = np.repeat(np.repeat(np.clip((im.astype(int) - 50) * 1.6, 0, 255).astype(np.uint8), s, 0), s, 1); im = np.stack([im] * 3, -1)
            for t, (a, b_) in enumerate(e):
                x0 = (t * 4 - X0) * s
                if x0 < 0 or x0 >= WW * s: continue
                yy = np.rint((y[a:b_] - Y0) * s).astype(int); m = (yy >= 0) & (yy < HH * s)
                for p, kk, bb in zip(yy[m], k[a:b_][m], b[a:b_][m]):
                    if bb > 60: im[p, x0:x0 + 4 * s] = PAL[kk % 10]
        else:
            g = np.repeat(np.arange(nz * nx), np.diff(off)); m = k == q[0]; Y = np.full(nz * nx, np.nan, np.float32); B = np.zeros(nz * nx, np.uint8); Y[g[m]] = y[m]; B[g[m]] = b[m]; Y = Y.reshape(nz, nx); B = B.reshape(nz, nx); from scipy import ndimage as N
            w = np.isfinite(Y); t = N.gaussian_filter(np.where(w, Y, 0), 12) / np.maximum(N.gaussian_filter(w.astype(np.float32), 12), 1e-3); im = np.concatenate([np.where(w, np.clip(128 + (Y - t) * 5, 1, 255), 0), B], 0).astype(np.uint8)
        Image.fromarray(im).save(f"{out}{i}.png"); print(out, i, j, im.shape)
