"""stripagree.py LABELS.zarr CANVAS ...: the strips' labels (tools/strips.py canvases) against a label volume of ours, voxel by place: at each mesh node the volume along the normal, -5 to 5 voxels; ink if any of it is ink,
blank if any is 1 and none ink. Prints the nodes where both know something, and how often they agree, all and by canvas where 50 or more are shared."""
import json, os, sys
import numpy as np
from numcodecs import Zstd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stripface import load, normals
L = sys.argv[1]; Z = Zstd(); B = 128; C = {}
def chunk(k):
    if k not in C: f = f"{L}/{k[0]}.{k[1]}.{k[2]}"; C[k] = np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape(B, B, B) if os.path.exists(f) else None
    return C[k]
def at(p):
    q = np.rint(p).astype(int); o = np.zeros(len(q), np.uint8); b = q // B
    for k in np.unique(b, axis=0):
        c = chunk(tuple(k)) if (k >= 0).all() else None
        if c is not None: s = (b == k).all(1); o[s] = c[tuple((q[s] - k * B).T)]
    return o
T = np.zeros((2, 2), int); shared = 0
for d in sys.argv[2:]:
    a, ok, m = load(d); n = normals(a); H, W = ok.shape; r = lambda x: x.reshape(H, 4, W, 4).mean((1, 3)) > .5; I = r(m["ink"] | (np.array(Image.open(d + "/partial.png")) > 0)); V = r(m["vouched"]); k = ok & (I | V); v = np.stack([at(a[k] + n[k] * t) for t in range(-5, 6)]); ink = (v > 127).any(0); bl = (v == 1).any(0) & ~ink; i = I[k]; t = np.array([[(i & ink).sum(), (i & bl).sum()], [(~i & ink).sum(), (~i & bl).sum()]]); T += t; C.clear()
    if t.sum() >= 50: shared += 1; print(os.path.basename(d), "both ink %d, strip ink / ours blank %d, strip blank / ours ink %d, both blank %d" % tuple(t.ravel()))
print("canvases sharing 50 nodes or more: %d of %d; all nodes: both ink %d, strip ink / ours blank %d, strip blank / ours ink %d, both blank %d" % (shared, len(sys.argv) - 2, *T.ravel()))
