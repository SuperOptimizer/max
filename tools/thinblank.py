"""thinblank.py IN.zarr OUT.zarr RATIO [SEED (1)]: written-face blank down to about RATIO times the ink: cells of 128^3 with ink keep all theirs; of the cells without ink so many are kept, drawn at random, as the ratio leaves room for, the others go whole
(blank by place too); if the cells with ink hold too much by themselves, blocks of 32^3 in them without ink go too, at random. Writes OUT and OUT-c8; prints before and after."""
import glob, os, shutil, sys, json, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
def n(f): a = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8); return f, int((a > 127).sum()), int((a == 1).sum())
def e0(f): a = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(4, 32, 4, 32, 4, 32); g = ~(a > 127).any((1, 3, 5)); return int(((a == 1).sum((1, 3, 5)) * g).sum())   # blank in blocks without ink
if __name__ == "__main__":
    I, O, R = sys.argv[1], sys.argv[2], float(sys.argv[3]); S = int(sys.argv[4]) if len(sys.argv) > 4 else 1; random.seed(S)
    with ProcessPoolExecutor(6) as e: C = list(e.map(n, sorted(glob.glob(I + "/*.*.*")), chunksize=16))
    ink = sum(c[1] for c in C); K = [c for c in C if c[1]]; b = b0 = sum(c[2] for c in K); E = [c for c in C if not c[1]]; random.shuffle(E)
    for c in E:
        if b + c[2] <= R * ink: K.append(c); b += c[2]
    o8 = O[:-5] + "-c8.zarr"; os.makedirs(O); os.makedirs(o8); D = {}; m = 0; e = sum(e0(c[0]) for c in K) if b > R * ink else 1; q0 = min(1., max(0., (b - R * ink) / e)); shutil.copy(I + "/.zarray", O); shutil.copy(I[:-5] + "-c8.zarr/.zarray", o8)
    for f, _, _ in K:
        k = os.path.basename(f); a = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(4, 32, 4, 32, 4, 32).transpose(0, 2, 4, 1, 3, 5).reshape(64, 32, 32, 32).copy(); g = (np.random.default_rng([S, *map(int, k.split("."))]).random(64) < q0) & ~(a > 127).any((1, 2, 3)); a[g] = 0; m += int((a == 1).sum())
        a = a.reshape(4, 4, 4, 32, 32, 32).transpose(0, 3, 1, 4, 2, 5).reshape(128, 128, 128)
        if not a.any(): continue
        open(f"{O}/{k}", "wb").write(Zstd(5).encode(a.tobytes())); v = [int(t) for t in k.split(".")]; q = [16 * (t % 8) for t in v]
        D.setdefault(tuple(t // 8 for t in v), np.zeros((128,) * 3, np.uint8))[q[0]:q[0] + 16, q[1]:q[1] + 16, q[2]:q[2] + 16] = a.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5))
    for k, v in D.items(): open(f"{o8}/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    print(os.path.basename(I), "ink %d; blank %d to %d (%.2f to %.2f of the ink; %d in cells with ink); cells %d to %d" % (ink, sum(c[2] for c in C), m, sum(c[2] for c in C) / ink, m / ink, b0, len(C), len(K)))
