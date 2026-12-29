"""beside.py OUT PRED [--mirror]: flat.py's OUT.png and OUT.npy beside a 2D net's picture of the same surface (PRED, a file or URL; the whole of the surface's grid; --mirror: it is stored as one reads it, left to right against the surface's columns: the other two are turned): the picture OUT-beside.png of three (scan, 3D map, 2D net), and how the 3D map ranks
the 2D net's ink (over .6) over its blank papyrus (under .15), with the map moved by 100 and 200 pixels of 9.6 um as the control"""
import io, json, sys, urllib.request
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; out, src = sys.argv[1:3]; h, w = json.load(open(out + ".json")); mir = "--mirror" in sys.argv; I = np.load(out + ".npy")[:, ::-1 if mir else 1]; H, W = I.shape
b = urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "python"}), timeout=120).read() if src.startswith("http") else open(src, "rb").read(); p = Image.open(io.BytesIO(b)).convert("L"); print("2D picture", p.size, "grid", (w, h))
p = np.array(p.resize((W, H), Image.BOX, (0, 0, p.size[0] * (w - 1) / w, p.size[1] * (h - 1) / h)))
def auc(a, i, b): A, B = np.bincount(a[i], minlength=256), np.bincount(a[b], minlength=256); return ((np.cumsum(B) - B / 2) * A).sum() / A.sum() / B.sum()
def at(dy, dx): a = np.zeros_like(I); a[max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = I[max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]; r = a > 0; return float(auc(a, r & (p > 153), r & (I > 0) & (p < 38) & (p > 0)))
print("ink %.3f of the surface; order of the 2D net's ink over its blank: %.3f; moved:" % ((p > 153)[I > 0].mean(), at(0, 0)), [round(at(*d), 3) for d in ((100, 0), (-100, 0), (0, 100), (0, -100), (200, 0), (0, 200))])
a = np.array(Image.open(out + ".png").convert("L")); m = (a.shape[1] - 20) // 2; k = a.shape[0]; a = np.concatenate([a[:, m - 1::-1], a[:, m:m + 20], a[:, :m + 19:-1]], 1) if mir else a; q = np.array(Image.fromarray(255 - p).resize((m, k), Image.BOX)); g = np.full((k, 20), 128, np.uint8); Image.fromarray(np.concatenate([a, g, q], 1)).save(out + "-beside.png")
json.dump(dict(pred=src.split("/")[-1], ink=float((p > 153)[I > 0].mean()), order=at(0, 0), moved=[at(*d) for d in ((100, 0), (-100, 0), (0, 100), (0, -100), (200, 0), (0, 200))]), open(out + "-beside.json", "w"))
