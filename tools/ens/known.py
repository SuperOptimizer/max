"""known.py: how many face voxels (ink or written-face blank) the labels of a list's line know in the window's cube (big.py, join.py)"""
import os, numpy as np
from numcodecs import Zstd
def box(z, o, d):
    v = np.zeros((d,) * 3, np.uint8); o = np.array(o)
    for c in np.ndindex(*((o + d - 1) // 128 - o // 128 + 1)):
        k = np.array(c) + o // 128; f = f"{z}/{k[0]}.{k[1]}.{k[2]}"
        if not os.path.exists(f): continue
        b = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128); a = np.maximum(k * 128, o); e = np.minimum(k * 128 + 128, o + d); v[tuple(slice(a[i] - o[i], e[i] - o[i]) for i in range(3))] = b[tuple(slice(a[i] - k[i] * 128, e[i] - k[i] * 128) for i in range(3))]
    return v
def known(l):
    w = l.split(); o = np.array(w[:3], float); d = int(w[3]); um = float(w[6]); A = np.array(w[8:], float).reshape(3, 4); h = int(1024 * 2.4 / um * A[0, 0] + .5); m = np.round(A[:, :3] @ (o + d / 2) + A[:, 3] - h / 2).astype(int); v = box(w[7], np.maximum(m, 0), h); return int(((v > 0) & (v != 2)).sum())
