"""clipnear.py IN.zarr OUT.zarr MM UM HELD.zarr ...: a label volume without what lies within MM of any labelled voxel of the held-out volumes: whole 8^3 blocks are set to unknown, by the companions NAME-c8.zarr, a block's
diagonal added so nothing nearer stays. Writes OUT.zarr and OUT-c8.zarr; IN is not changed. Prints ink and blank voxels before and after."""
import glob, json, os, shutil, sys
import numpy as np
from numcodecs import Zstd
from scipy.spatial import cKDTree
I, O, MM, UM = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); Z = Zstd(level=5); c8 = lambda p: p.removesuffix(".zarr") + "-c8.zarr"
def occupied(p):
    C = c8(p); B = json.load(open(C + "/.zarray"))["chunks"]; P = [np.zeros((0, 3), int)]
    for f in glob.glob(C + "/*.*.*"): P.append(np.argwhere(np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape(B)) + np.array([int(v) for v in os.path.basename(f).split(".")]) * B)
    return np.concatenate(P)
assert not os.path.exists(O) and not os.path.exists(c8(O)); T = cKDTree(np.concatenate([occupied(h) for h in sys.argv[5:]])); r = MM * 1000 / UM / 8 + 3 ** .5; n = np.zeros((2, 3), np.int64)
B = json.load(open(I + "/.zarray"))["chunks"]; S = json.load(open(c8(I) + "/.zarray")); Bc = S["chunks"]; os.makedirs(O); os.makedirs(c8(O)); shutil.copyfile(I + "/.zarray", O + "/.zarray"); shutil.copyfile(c8(I) + "/.zarray", c8(O) + "/.zarray"); K = {}
def one(f):
    k = np.array([int(v) for v in os.path.basename(f).split(".")]); a = np.frombuffer(Z.decode(open(f, "rb").read()), np.uint8).reshape(B).copy(); n0 = ((a > 127).sum(), (a == 1).sum(), (a == 2).sum()); b = a.reshape(B[0] // 8, 8, B[1] // 8, 8, B[2] // 8, 8); m = b.max((1, 3, 5)); q = np.argwhere(m); near = q[T.query(q + k * np.array(B) // 8, distance_upper_bound=r)[0] < r]
    for z, y, x in near: b[z, :, y, :, x] = 0
    n1 = ((a > 127).sum(), (a == 1).sum(), (a == 2).sum()); m = b.max((1, 3, 5))
    if m.any(): open(f"{O}/{os.path.basename(f)}", "wb").write(Z.encode(a.tobytes()))
    return k, m, (n0, n1)
from concurrent.futures import ProcessPoolExecutor   # by fork: T, B and the rest are there
import multiprocessing as mp
with ProcessPoolExecutor(int(os.environ.get("JOBS", "8")), mp_context=mp.get_context("fork")) if os.name != "nt" else __import__("contextlib").nullcontext() as ex:
    for k, m, c in (ex.map(one, glob.glob(I + "/*.*.*"), chunksize=16) if ex else map(one, glob.glob(I + "/*.*.*"))):
        n += np.array(c)
        if not m.any(): continue
        o = k * np.array(B) // 8; kc = tuple(o // Bc); C = K.setdefault(kc, np.zeros(Bc, np.uint8)); s = o - np.array(kc) * Bc; C[tuple(slice(u, u + v) for u, v in zip(s, m.shape))] = m[tuple(slice(0, w - u) for u, w in zip(s, Bc))]
for k, C in K.items(): open(c8(O) + "/%d.%d.%d" % k, "wb").write(Z.encode(C.tobytes()))
print(os.path.basename(O), "ink %d -> %d, blank %d -> %d, by place %d -> %d" % (n[0, 0], n[1, 0], n[0, 1], n[1, 1], n[0, 2], n[1, 2]))
