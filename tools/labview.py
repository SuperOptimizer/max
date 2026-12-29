"""labview.py CT.zarr/LEVEL LABELS.zarr OUT.png [N (4)] [SIZE (160)]: N places of the labels on the CT, a row each: the cut across the scroll's axis and the cut along it, plain and with
the label voxels (red ink, blue blank); places are drawn among the chunks with ink, spread over them"""
import glob, os, sys
import numpy as np
from numcodecs import Zstd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zr import read
ct, la, out = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 4; S = int(sys.argv[5]) if len(sys.argv) > 5 else 160; F = sorted(glob.glob(la + "/*.*.*")); G = []
for f in F:
    v = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128)
    if (v > 200).sum() > 3000: G.append((f, v))
R = []
for f, v in [G[i] for i in np.linspace(0, len(G) - 1, n).astype(int)]:
    k = np.array([int(t) for t in os.path.basename(f).split(".")]) * 128; p = np.argwhere(v > 200); z = np.bincount(p[:, 0]).argmax(); q = p[p[:, 0] == z]; c = k + q[len(q) // 2]; W = []
    for a, d in ((0, (1, S, S)), (1, (S, 1, S))):
        o = np.maximum(c - np.array(d) // 2, 0); b = read(ct, *map(int, o), *d).squeeze(); l = read(la, *map(int, o), *d).squeeze(); g = np.stack([b] * 3, -1).astype(np.float32); m = g.copy()
        m[l > 127] = m[l > 127] * .55 + np.array((255, 30, 30)) * .45; m[(l > 0) & (l <= 127)] = m[(l > 0) & (l <= 127)] * .55 + np.array((40, 90, 255)) * .45
        W += [np.kron(t.clip(0, 255).astype(np.uint8), np.ones((3, 3, 1), np.uint8)) for t in (g, m)]
    print(os.path.basename(f), "zyx", *c); R.append(np.concatenate(W, 1))
Image.fromarray(np.concatenate(R)).save(out)
