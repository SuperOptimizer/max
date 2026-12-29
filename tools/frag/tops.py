"""tops.py SHT OUT.png [N 24]: a .sht's largest sheets as pictures: height less its smooth trend; prints every sheet's area seen along y, number, share of its bounding box"""
import sys, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as N
def read(f):
    h = open(f, "rb"); _, z0, nz, nx, d, ns = h.readline().split(); S = []
    for _ in range(int(ns)): n = int(np.fromfile(h, np.int64, 1)[0]); k = int(np.fromfile(h, np.int32, 1)[0]); S.append((k, np.fromfile(h, np.int32, n), np.fromfile(h, np.int32, n), np.fromfile(h, np.float32, n), np.fromfile(h, np.uint8, n), np.fromfile(h, np.int64, n)))
    return int(z0), int(nz), int(nx), S
if __name__ == "__main__":
    z0, nz, nx, S = read(sys.argv[1]); S.sort(key=lambda s: -len(s[1])); c = 16 * (8.139e-4) ** 2; print(len(S), "sheets; cm2:", " ".join("%.1f(%d)" % (len(s[1]) * c, s[0]) for s in S[:80])); m = int(sys.argv[3]) if len(sys.argv) > 3 else 24; T = []
    for k, i, j, y, b, _ in S[:m]:
        Y = np.full((nz, nx), np.nan, np.float32); Y[i, j] = y; w = np.isfinite(Y); t = N.gaussian_filter(np.where(w, Y, 0), 12) / np.maximum(N.gaussian_filter(w.astype(np.float32), 12), 1e-3); im = Image.fromarray(np.where(w, np.clip(128 + (Y - t) * 5, 30, 255), 0).astype(np.uint8)[::2, ::2]); ImageDraw.Draw(im).text((2, 2), "%d  %.1f cm2" % (k, len(i) * c), fill=255); T.append(np.asarray(im))
    q = max(1, int(round((m * T[0].shape[0] / T[0].shape[1]) ** .5))); T += [T[0] * 0] * (-len(T) % q); Image.fromarray(np.concatenate([np.concatenate(T[r:r + q], 1) for r in range(0, len(T), q)], 0)).save(sys.argv[2])
