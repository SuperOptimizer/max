"""render.py PLACES OUT [--fine] [--half N (28)] (on the rented machine): the CT along the normals of each place (prep.py's npz) from the bucket's raw chunks: OUT/NAME/native.npy u8 [57][H][W], a layer a native
voxel, -N..N along n = d_row x d_col; with --fine the same surface in the 2.4 um scan at its own scale: OUT/NAME/fine.npy u8 [94][H'][W']. Chunks are kept in /root/ct."""
import glob, json, os, sys, threading, urllib.error, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from scipy import ndimage as ndi
C = 128
class Store:
    def __init__(self, url):
        self.u = url + "/0"; self.d = "/root/ct/" + url.split("/")[-1]; os.makedirs(self.d, exist_ok=True); self.shape = json.load(urllib.request.urlopen(self.u + "/.zarray", timeout=60))["shape"]
    def file(self, k): return f"{self.d}/{k[0]}_{k[1]}_{k[2]}"
    def get(self, k):
        f = self.file(k)
        for t in range(8):
            try: b = urllib.request.urlopen("%s/%d/%d/%d" % (self.u, *k), timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code == 404: b = b""; break
            except Exception: pass
        else: raise RuntimeError("chunk %s" % (k,))
        assert len(b) in (0, C ** 3), len(b); p = f + ".p%d" % threading.get_ident(); open(p, "wb").write(b); os.replace(p, f)
    def fetch(self, K, n=96):
        K = [k for k in sorted(K) if all(0 <= k[i] * C < self.shape[i] for i in range(3)) and not os.path.exists(self.file(k))]
        with ThreadPoolExecutor(n) as e: list(e.map(self.get, K))
        return len(K)
    def read(self, lo, hi):
        """a missing file is an error unless it lies outside the scan"""
        lo, hi = np.asarray(lo), np.asarray(hi); o = np.zeros(hi - lo, np.uint8); L = np.maximum(lo, 0); U = np.minimum(hi, self.shape)
        if (U <= L).any(): return o
        for z in range(L[0] // C, (U[0] - 1) // C + 1):
            for y in range(L[1] // C, (U[1] - 1) // C + 1):
                for x in range(L[2] // C, (U[2] - 1) // C + 1):
                    f = self.file((z, y, x))
                    if os.path.getsize(f) == 0: continue
                    b = np.fromfile(f, np.uint8).reshape(C, C, C); k = np.array([z, y, x]) * C; a, e = np.maximum(lo, k), np.minimum(hi, k + C)
                    o[tuple(slice(*t) for t in zip(a - lo, e - lo))] = b[tuple(slice(*t) for t in zip(a - k, e - k))]
        return o
def surface(q, s=1.):
    """the place's pixels [H, W, 3] and unit normals at s pixels a native pixel, in native voxels"""
    P, px = q["P"], float(q["px"]); H, W = (int(v * s) for v in q["HW"]); ok = np.isfinite(P).all(-1); r = max(8 / px, .7); w = np.maximum(ndi.gaussian_filter(ok.astype(np.float32), r), .02)[..., None]
    g = np.stack([ndi.gaussian_filter(np.nan_to_num(P[..., k]), r) for k in range(3)], -1) / w; n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    y, x = np.meshgrid(np.arange(H) / s / px, np.arange(W) / s / px, indexing="ij"); up = lambda a: np.stack([ndi.map_coordinates(a[..., k], [y, x], order=1, mode="nearest") for k in range(3)], -1).astype(np.float32)
    n = up(n); return up(P), n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9), H, W
class Fine:
    """native -> 2.4 um positions of a place. 0841: the matrix its mesh was brought over by, backwards, so exactly its own 2.4 um mesh. 1451 and 0139: the refined registration (reg/SCROLL beside this file; tools/stos.py's Reg):
    the matrix alone is off by 10 to 115 voxels of 2.4 um there"""
    def __init__(self, f, M):
        self.M, self.F = np.asarray(M), None; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reg", os.path.basename(f).split("-")[0])
        if "0841" not in f: j = json.load(open(d + "/field.json")); self.F = np.fromfile(d + "/field.f32", "<f4").reshape(j["shape"]); self.o, self.h = np.array(j["origin_xyz"]), j["spacing"]
    def __call__(self, p):
        x = p[..., ::-1].astype(np.float64)
        if self.F is not None: g = np.moveaxis(((x - self.o) / self.h)[..., ::-1], -1, 0); x = x + np.stack([ndi.map_coordinates(self.F[..., k], g, order=1, mode="nearest") for k in range(3)], -1)
        return (x @ self.M[:, :3].T + self.M[:, 3])[..., ::-1].astype(np.float32)
    def turn(self, p, n): v = self(p + 4 * n) - self(p); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def box(p, n, k, T):
    q = p[k][None] + n[k][None] * np.array([T.min(), T.max()])[:, None, None]; return np.floor(q.min((0, 1))).astype(int) - 1, np.ceil(q.max((0, 1))).astype(int) + 2
def tile(a):
    S, p, n, T = a; k = np.isfinite(p).all(-1); o = np.zeros((len(T), *k.shape), np.uint8)
    if not k.any(): return o
    lo, hi = box(p, n, k, T); q = p[k][None] + n[k][None] * T[:, None, None]
    o[:, k] = np.clip(np.rint(ndi.map_coordinates(S.read(lo, hi), (q - lo).reshape(-1, 3).T, order=1, output=np.float32, mode="nearest")), 0, 255).reshape(len(T), -1); return o
def stack(S, p, n, T, f, pool):
    """tiles of 64 pixels; the chunks of each tile's box are fetched first"""
    H, W = p.shape[:2]; q = 64; J = [(i, j) for i in range(0, H, q) for j in range(0, W, q)]; K = set()
    for i, j in J:
        a, b = p[i:i + q, j:j + q], n[i:i + q, j:j + q]; k = np.isfinite(a).all(-1)
        if k.any(): lo, hi = box(a, b, k, T); K |= {(z, y, x) for z in range(lo[0] // C, (hi[0] - 1) // C + 1) for y in range(lo[1] // C, (hi[1] - 1) // C + 1) for x in range(lo[2] // C, (hi[2] - 1) // C + 1)}
    print("   chunks fetched", S.fetch(K), "of", len(K), flush=True); o = np.lib.format.open_memmap(f + ".npy", "w+", np.uint8, (len(T), H, W))
    for (i, j), r in zip(J, pool.map(tile, ((S, p[i:i + q, j:j + q], n[i:i + q, j:j + q], T) for i, j in J), chunksize=8)): o[:, i:i + q, j:j + q] = r
    o.flush()
def main():
    I, O = sys.argv[1:3]; N = int(sys.argv[sys.argv.index('--half') + 1]) if '--half' in sys.argv else 28
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for f in sorted(glob.glob(I + "/*.npz")):
            q = np.load(f); n = os.path.basename(f)[:-4]; o = f"{O}/{n}"; os.makedirs(o, exist_ok=True); print(n, flush=True)
            if not os.path.exists(o + "/native.ok"):
                p, m, H, W = surface(q); stack(Store(str(q["native"])), p, m, np.arange(-N, N + 1.), o + "/native", pool); open(o + "/native.ok", "w").write(f"{2 * N + 1} {H} {W}")
            if "--fine" in sys.argv and not os.path.exists(o + "/fine.ok"):
                M = q["M"]; s = float(np.linalg.norm(M[:, 0])); p, m, H, W = surface(q, s); F = Fine(f, M); bad = ~np.isfinite(p).all(-1); z = np.where(bad[..., None], 0, p); u, v = F(z), F.turn(z, np.nan_to_num(m)); u[bad] = np.nan; stack(Store(str(q["fine"])), u, v, np.arange(-47, 47.) + .5, o + "/fine", pool); open(o + "/fine.ok", "w").write(f"94 {H} {W}")
if __name__ == "__main__": main()
