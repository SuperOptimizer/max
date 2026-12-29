"""airink.py LABELS.zarr CT.zarr/LEVEL OUT.zarr [T]: ink and written-face blank with no papyrus under them to unknown: a voxel stays when the CT, a mean over 3^3, is over T there or in one of its six neighbours. T: grey level between air and papyrus (left out: Otsu's
cut of the CT round the labelled face, in 600 to 1,200 of the cells). Writes OUT and OUT-c8; prints T and what went."""
import glob, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import Zstd
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from zr import read
L, C, O = sys.argv[1:4]; B = 128; rd = lambda p: np.frombuffer(Zstd().decode(open(p, "rb").read()), np.uint8).reshape(B, B, B)
def ct(k, n=1): lo = np.array(k) * B - 3; o = np.maximum(lo, 0); v = read(C, *map(int, o), *map(int, lo + B * np.array(n) + 6 - o)); return np.pad(v, [(int(a - b), 0) for a, b in zip(o, lo)])
soft = lambda v: ndi.uniform_filter(v.astype(np.float32), 3)
on = lambda a: (a > 0) & (a != 2)   # soft values too
key = lambda f: tuple(int(v) for v in os.path.basename(f).split("."))
def hist(f): a = rd(f); m = on(a); return np.histogram(soft(ct(key(f)))[3:-3, 3:-3, 3:-3][ndi.binary_dilation(m, iterations=4)], 256, (0, 256))[0] if m.any() else np.zeros(256, int)
def one(x):   # (the chunks of a cell of 4^3 at once: their CT is read and unpacked in one piece, not 27 chunks for each)
    F, T = x; R = []; A = {f: rd(f).copy() for f in F}; W = [key(f) for f in F if on(A[f]).any()]
    if W: lo = np.min(W, 0); V = ct(lo, np.max(W, 0) - lo + 1)
    for f in F:
        a = A.pop(f); m = on(a); n = np.zeros(4, int)
        if m.any(): u = [slice(B * int(v), B * int(v) + B + 6) for v in np.array(key(f)) - lo]; q = soft(V[tuple(u)]) > T; p = q[3:-3, 3:-3, 3:-3] | q[2:-4, 3:-3, 3:-3] | q[4:-2, 3:-3, 3:-3] | q[3:-3, 2:-4, 3:-3] | q[3:-3, 4:-2, 3:-3] | q[3:-3, 3:-3, 2:-4] | q[3:-3, 3:-3, 4:-2]; g = m & ~p; n[:] = (a > 128).sum(), (g & (a > 128)).sum(), (m & (a <= 128)).sum(), (g & (a <= 128)).sum(); a[g] = 0
        if a.any(): open(f"{O}/{os.path.basename(f)}", "wb").write(Zstd(5).encode(a.tobytes()))
        R.append((key(f), a.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5)), n))
    return R
if __name__ == "__main__":
    F = glob.glob(L + "/*.*.*"); o8 = O[:-5] + "-c8.zarr"; os.makedirs(O); os.makedirs(o8); m = json.load(open(L + "/.zarray")); json.dump(m, open(O + "/.zarray", "w")); m["shape"] = [(s + 7) // 8 for s in m["shape"]]; json.dump(m, open(o8 + "/.zarray", "w")); D = {}; n = np.zeros(4, int)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        if len(sys.argv) > 4: T = float(sys.argv[4])
        else: h = sum(e.map(hist, sorted(F)[::max(len(F) // 600, 1)], chunksize=2)).astype(float); h[0] = 0; x = np.arange(256); w = h.cumsum(); s = (h * x).cumsum(); T = float(np.argmax((s[-1] * w / w[-1] - s) ** 2 / np.maximum(w * (w[-1] - w), 1)))
        G = {}; [G.setdefault(tuple(v // 4 for v in key(f)), []).append(f) for f in F]
        for k, s, c in (r for R in e.map(one, [(g, T) for _, g in sorted(G.items())]) for r in R):
            n += c
            if s.any(): D.setdefault(tuple(v // 8 for v in k), np.zeros((B, B, B), np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in k)] = s
    for k, v in D.items(): open(f"{o8}/%d.%d.%d" % k, "wb").write(Zstd(5).encode(v.tobytes()))
    print(os.path.basename(L), "T %.0f; ink %d, off the papyrus %d; blank %d, off it %d" % (T, *n))
