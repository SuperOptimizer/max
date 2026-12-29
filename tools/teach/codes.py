"""codes.py LABELS.zarr OUT.zarr ZONE PART: which votes made each voxel of a label volume made by labels3d.py from votes0139.py's canvases (stripseg.py's ZONE of them, with code.png beside): u8, the same grid.
ink voxels: the votes over their cutoffs at the nearest inked pixel (R 1, S 2, T 4, C 8; two or more are set). blank voxels (1): 16 + the votes under their low cutoff, all that took part. blank by place (2): 32.
unknown: 0. The pixels are carried to the written face as labels3d.py does. Prints voxels by code, and how far the nearest pixel was."""
import collections, glob, json, os, sys
import numpy as np, tifffile
from numcodecs import Zstd
from PIL import Image
from scipy.spatial import cKDTree
sys.path.insert(0, "tools"); import hlabels, labels3d
L, O, ZN = sys.argv[1:4]; PART = int(sys.argv[4]); Z = Zstd(5); B = 128; P = collections.defaultdict(list)   # PART: the bits of the votes that took part
for d in sorted(glob.glob(ZN + "/*")):
    c = hlabels.Canvas(d); n = c.normals(); g = labels3d.face(c, False); code = np.array(Image.open(d + "/code.png")); i, j = np.nonzero(c.ink); k = (i % 2 == 0) & (j % 2 == 0) | (np.random.default_rng(0).random(len(i)) < .05); i, j = i[k], j[k]; f = g[np.minimum(i // 4, g.shape[0] - 1), np.minimum(j // 4, g.shape[1] - 1)]; p = labels3d.up(c.a, i * c.s, j * c.s) + labels3d.up(n, i * c.s, j * c.s) * f[:, None]; w = np.isfinite(p).all(-1); p, q = p[w].astype(np.float32), code[i[w], j[w]]
    b = np.floor(p / B).astype(int)
    for u in np.unique(b, axis=0): s = (b == u).all(1); P[tuple(u)].append((p[s], q[s]))
P = {k: (np.concatenate([a for a, _ in v]), np.concatenate([a for _, a in v])) for k, v in P.items()}; os.makedirs(O); j = json.load(open(L + "/.zarray")); json.dump(j, open(O + "/.zarray", "w")); n = collections.Counter(); far = []
for f in glob.glob(L + "/*.*.*"):
    k = np.array([int(v) for v in os.path.basename(f).split(".")]); a = np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape(B, B, B); o = np.where(a == 1, 16 + PART, np.where(a == 2, 32, 0)).astype(np.uint8); v = np.argwhere(a > 2)
    if len(v):
        N = [P[t] for t in map(tuple, k + np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)) if t in P]; T = cKDTree(np.concatenate([x for x, _ in N])); C = np.concatenate([x for _, x in N]); t, m = T.query(v + k * B); o[tuple(v.T)] = C[m]; far.append(t)
    u, c = np.unique(o, return_counts=True); n.update(dict(zip(map(int, u), map(int, c)))); open(f"{O}/{os.path.basename(f)}", "wb").write(Z.encode(o.tobytes()))
far = np.concatenate(far); n.pop(0, None); print(dict(sorted(n.items()))); print("nearest inked pixel, voxels: median %.2f, 99%% %.2f, over 4: %.5f" % (np.median(far), np.percentile(far, 99), (far > 4).mean())); assert not [c for c in n if c < 16 and bin(c).count("1") < 2]
