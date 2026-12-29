"""fragct.py FRAGDIR ZARR_URL [--fetch CACHE [N]]: which chunks of a DLS fragment's scan (3.24 um zarr, level 1 = 6.48 um) the trainer's crops round the labelled surface need, and their size.
The papyrus itself is found on level 4 (51.84 um): chunks holding only air are not fetched, their voxels stay 0 as in the masked scans of the scrolls. A crop is 192 voxels of 9.36 um; centres are the
labelled places (mask), a coarse grid of them."""
import concurrent.futures as cf, itertools, json, os, subprocess, sys, urllib.request
import numpy as np
from numcodecs import Blosc
from scipy import ndimage as ndi
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError: pass
    raise SystemExit("failed " + u)
def level(d, u, l):
    f = "%s/L%d.npy" % (d, l)
    if os.path.exists(f): return np.load(f)
    a = json.loads(get("%s/%d/.zarray" % (u, l))); s, c = a["shape"], a["chunks"]; V = np.zeros([-(-x // y) * y for x, y in zip(s, c)], a["dtype"]); K = list(itertools.product(*[range(-(-x // y)) for x, y in zip(s, c)]))
    with cf.ThreadPoolExecutor(4) as ex:
        for k, b in zip(K, ex.map(lambda k: get("%s/%d/%d/%d/%d" % (u, l, *k)), K)):
            if b: V[tuple(slice(i * n, i * n + n) for i, n in zip(k, c))] = np.frombuffer(Blosc().decode(b), a["dtype"]).reshape(c)
    V = V[tuple(slice(0, x) for x in s)]; np.save(f, V); return V
def otsu(v):
    h, e = np.histogram(v, 512); c = (e[1:] + e[:-1]) / 2; w = np.cumsum(h) / h.sum(); m = np.cumsum(h * c) / h.sum(); return c[np.nanargmax((m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9))]
def need(d, u, um=9.36, crop=192):
    V = level(d, u, 4).astype(np.float32); G = ndi.gaussian_filter(V, 1); t = otsu(G[G > 0]); pap = G > t; s = np.load(d + "/surf.npz"); p = s["p"][::8, ::8]; m = (s["mask"] > .5)[::8, ::8]; p = p[m & np.isfinite(p).all(-1)] / 16
    l, n = ndi.label(pap); hit = np.bincount(l[tuple(np.clip(np.rint(p).astype(int), 0, np.array(V.shape) - 1).T)], minlength=n + 1); hit[0] = 0; pap = ndi.binary_dilation(l == hit.argmax(), iterations=4)   # .2 mm of air stays
    r = crop / 2 * um / 51.84; R = np.zeros_like(pap); step = 4
    q = np.unique((p // step).astype(int), axis=0) * step + step // 2
    for c in q: R[tuple(slice(max(int(x - r - 2), 0), int(x + r + 3)) for x in c)] = True
    M = pap & R; return M, sorted({tuple(int(v) for v in k) for k in np.unique(np.argwhere(M) // 16, axis=0)}) , t, len(q)
if __name__ == "__main__":
    d, u = sys.argv[1:3]; M, K, t, n = need(d, u); r = np.random.default_rng(0); smp = [K[i] for i in r.choice(len(K), min(12, len(K)), False)]; sz = [len(get("%s/1/%d/%d/%d" % (u, *k)) or b"") for k in smp]
    print(d, "places", n, "papyrus above", round(float(t)), "level-1 chunks", len(K), "of", int(np.prod([-(-x // 16) for x in M.shape])), "mean %.2f MB, in all %.1f GB" % (np.mean(sz) / 1e6, len(K) * np.mean(sz) / 1e9), "| after at 9.36 um: %.2f GB raw u8" % (M.sum() * (51.84 / 9.36) ** 3 / 1e9))
