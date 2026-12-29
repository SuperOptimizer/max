"""minus.py IN.zarr KNOWN.zarr OUT.zarr [CM2UM (9.362)]: IN without what KNOWN (a better source of the same scan) says: unknown where KNOWN has ink or blank on the face, or where a 2 of KNOWN stands under it. Writes OUT and OUT-c8; prints voxels
that stay, and before that how often the two agree where both know the face."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
B = 128; I, K, O = sys.argv[1:4]
def rd(f): return np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(B, B, B)
def one(f):
    k = os.path.basename(f); a = rd(f).copy(); g = f"{K}/{k}"; c = np.zeros(4, np.int64)
    if os.path.exists(g): b = rd(g); w = (a > 0) & (a != 2) & (b > 0) & (b != 2); c = np.bincount((2 * (b[w] > 2) + (a[w] > 2)).astype(int), minlength=4); a[b > 0] = 0
    if a.any(): open(f"{O}/{k}", "wb").write(Zstd(5).encode(a.tobytes()))
    return k, a.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)), np.array([(a > 2).sum(), (a == 1).sum(), (a == 2).sum(), (a > 0).sum() * 200 >= a.size]), c
if __name__ == "__main__":
    os.makedirs(O); o8 = O[:-5] + "-c8.zarr"; os.makedirs(o8); m = json.load(open(I + "/.zarray")); json.dump(m, open(O + "/.zarray", "w")); m["shape"] = [(s + 7) // 8 for s in m["shape"]]; json.dump(m, open(o8 + "/.zarray", "w")); C = {}; n = np.zeros(4, np.int64); c = np.zeros(4, np.int64)
    with ProcessPoolExecutor(6) as e:
        for k, s, p, q in e.map(one, glob.glob(I + "/*.*.*"), chunksize=16):
            n += p; c += q; k = [int(v) for v in k.split(".")]
            if s.any(): C.setdefault(tuple(v // 8 for v in k), np.zeros((B, B, B), np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in k)] = s
    for k, v in C.items(): open(f"{o8}/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    print("where both know the face: known blank, here blank %d, here ink %d; known ink, here blank %d, here ink %d" % tuple(c)); print("stay: ink %d, blank %d, by place %d voxels; %d cells" % tuple(n))
