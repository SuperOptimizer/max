"""flat.py SURFACE MAP SCAN OUT [--labels PNG]: a gambiarra map and its scan along a published surface, for looking only. SURFACE: the URL or path of a .tifxyz folder in the scan's own 2.4 um voxels; MAP: the joined zarr; SCAN: the URL of the scan's 4.8 um level; OUT.png: the scan
at the surface beside the map (its highest value within 9 voxels of 4.8 um on either side), a pixel 9.6 um or coarser; OUT.npy: the map's codes at 9.6 um a pixel, u8; OUT.json: the surface's own grid. Prints the share of the surface over 0 and over 1. Needs BOX, max's program box, Pillow, numpy"""
import io, json, multiprocessing, os, shutil, subprocess, sys, tempfile, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from get import Scan
Image.MAX_IMAGE_PIXELS = None; C, R, RB = 128, 9, 256; tmp = tempfile.mkdtemp(); G = {}
def get(u): return open(u, "rb").read() if not u.startswith("http") else urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=120).read()
def memory():   # what this container may use
    try: return min(int(open("/sys/fs/cgroup/memory.max").read()), os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError): return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
def chunk(d, k):
    t = f"{tmp}/{os.getpid()}-{threading.get_ident()}"; subprocess.run([os.environ["BOX"], d, *(str(v * C) for v in k), *[str(C)] * 3, t], check=True, stdout=subprocess.DEVNULL, env={**os.environ, "NT_VC_DEBLOCK": "0"}); return np.fromfile(t, np.uint8).reshape(C, C, C)
def rows(r):   # RB rows of pixels from r: the map's highest value and the scan's mean, for the pixels that are on the surface
    P, N, g, mp, ct = (G[k] for k in ("P", "N", "g", "mp", "ct")); q = np.argwhere(g[r:r + RB]); q[:, 0] += r; best, mean = np.zeros(len(q), np.uint8), np.zeros(len(q), np.float32)
    if not len(q): return r, best, mean
    E, F = G.setdefault("E", ThreadPoolExecutor(6)), G.setdefault("F", ThreadPoolExecutor(16)); sc = G.get("sc") or G.setdefault("sc", Scan(ct, f"{tmp}/ct{os.getpid()}", 16)); w3 = np.array([1 << 40, 1 << 20, 1]); X, D = P[q[:, 0], q[:, 1]], N[q[:, 0], q[:, 1]]
    def at(d): y = np.floor(X + D * d + .5).astype(np.int64); k = (y // C) @ w3; s = np.argsort(k, kind="stable"); c = np.flatnonzero(np.diff(k[s], prepend=k[s[0]] - 1)); return y % C, k, s, c
    Y = [at(d) for d in range(-R, R + 1)]; near = Y[R - 2:R + 3]; pos = lambda A: [(int(k >> 40), int(k >> 20 & 0xFFFFF), int(k & 0xFFFFF)) for k in A]; U, L = (np.unique(np.concatenate([k[s[c]] for _, k, s, c in y])) for y in (Y, near))
    list(F.map(lambda k: sc.box([v * C for v in k], [C] * 3), pos(L))); M = dict(zip(U.tolist(), E.map(lambda k: chunk(mp + "/0", k), pos(U)))); K = dict(zip(L.tolist(), E.map(lambda k: chunk(sc.d, k), pos(L))))
    def take(A, y):
        z, k, s, c = y; o = np.zeros(len(k), np.uint8)
        for a, e in zip(c, [*c[1:], len(s)]): w = s[a:e]; o[w] = A[int(k[w[0]])][z[w, 0], z[w, 1], z[w, 2]]
        return o
    for y in Y: best = np.maximum(best, take(M, y))
    for y in near: mean += take(K, y) / 5
    sc.drop()
    return r, best, mean
def main():
    sf, mp, ct, out = sys.argv[1:5]; sf = sf.rstrip("/") + "/"; m = json.loads(get(sf + "meta.json")); p = np.stack([np.array(Image.open(io.BytesIO(get(sf + a + ".tif")))) for a in "zyx"], -1).astype(np.float32); ok = (p > 0).all(-1); st = 1 / m["scale"][0]; f = max(1, round(st / 4)); print("grid", p.shape, "step", st, "voxels,", f, "pixels a step")
    p = (p + .5) / 2 - .5; p[~ok] = np.nan; u = np.gradient(p, axis=0); v = np.gradient(p, axis=1); n = np.cross(u, v); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    def fine(a):   # f pixels a step, linear; nan where a corner is missing
        h, w = a.shape[:2]; y, x = np.arange((h - 1) * f) / f, np.arange((w - 1) * f) / f; i, j = y.astype(int), x.astype(int); s, t = (y - i)[:, None, None].astype(np.float32), (x - j)[None, :, None].astype(np.float32); return (a[i][:, j] * (1 - s) + a[i + 1][:, j] * s) * (1 - t) + (a[i][:, j + 1] * (1 - s) + a[i + 1][:, j + 1] * s) * t
    P, N = fine(p), fine(n); g = np.isfinite(P).all(-1) & np.isfinite(N).all(-1); H, W = g.shape; I, S = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8); G.update(P=P, N=N, g=g, mp=mp, ct=ct); k = 0
    with multiprocessing.get_context("fork").Pool(max(1, min(int(os.environ.get("CORES") or os.cpu_count()) // 3, memory() // 7_500_000_000))) as pool:
        for r, best, mean in pool.imap_unordered(rows, range(0, H, RB)):
            q = np.nonzero(g[r:r + RB]); I[r:r + RB][q] = best; S[r:r + RB][q] = mean; k += RB; print(f"rows {min(k, H)} of {H}", flush=True)
    json.dump(list(p.shape[:2]), open(out + ".json", "w")); np.save(out + ".npy", I); a = g & (I > 0); print("%.1f cm2 of surface; over 0: %.4f, over 1: %.4f, over 2: %.4f of it" % (g.sum() * (st / f * 2.4e-4) ** 2, *((I[a] > 128 + 10 * v).mean() for v in (0, 1, 2))))
    lo, hi = np.percentile(S[g], [1, 99]); s = np.clip((S.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255) * g; i = 255 / (1 + np.exp(-(I.astype(np.float32) - 127.5) / 10)) * a; L = [s, 255 - i * 1. - 255 * ~g]; L[1] = np.where(g, 255 - i, 255)
    if "--labels" in sys.argv: L.append(np.array(Image.open(sys.argv[sys.argv.index("--labels") + 1]).convert("L").resize((W, H))))
    k = max(1, int(np.ceil(max(W * len(L), H) / 5000))); L = [np.array(Image.fromarray(x.astype(np.uint8)).resize((W // k, H // k), Image.BOX)) for x in L]; w = np.full((H // k, 20), 128, np.uint8); Image.fromarray(np.concatenate(sum(([x, w] for x in L), [])[:-1], 1)).save(out + ".png"); print("picture:", k, "pixels in one,", 9.6 * k * st / f / 4, "um a pixel")
main()
shutil.rmtree(tmp, True)
