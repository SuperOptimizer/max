"""gpcheck.py G SET.zarr MAP.zarr/LEVEL NAME OUT.tsv SHARDS.txt: do letters placed on a scan lie on a 3D ink map made from that scan alone? For each segment (canvas dirs G/SEG-*), the share of (ink, blank) node pairs the map puts in the right order
(AUC), the map averaged over the label's own shell (2 voxels inside the face to 1 outside): with the labels where they are, moved along the normal (outward +) and along the sheet by 1 mm each way (26 nodes). Ink and blank are what
SET has on the face. A map never becomes a label here."""
import glob, os, shutil, sys
import numpy as np, tifffile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from numcodecs import Zstd
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from stripface import normals, T
import json, subprocess
G, S, M, N, O, B = sys.argv[1:7]; R_ = O + ".raw"; ZS = (-16, -12, -8, -4, -2, 0, 2, 4, 8, 12, 16); XY = ((26, 0), (-26, 0), (0, 26), (0, -26)); K = [("n", z) for z in ZS] + [("s", d) for d in XY]
def look(p):
    q = np.rint(p).astype(int); v = np.zeros(len(q), np.uint8); u, w = np.unique((q // 128) @ (1 << 20, 1 << 10, 1), return_inverse=True)
    for i, c in enumerate(u):
        f = f"{S}/{c >> 20}.{c >> 10 & 1023}.{c & 1023}"
        if os.path.exists(f): s = w == i; v[s] = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128)[tuple((q[s] % 128).T)]
    return v
def raw(k):   # a shard of 512^3 unpacked once, read by all
    z, y, x = k; subprocess.run([os.environ["MAX_BOX"], M, *map(str, (z * 512, y * 512, x * 512, 512, 512, 512)), f"{R_}/{z}.{y}.{x}"], check=True)
def profile(a, n, ok):   # nearest voxel; what was not fetched is nan
    o = np.full((len(T), *ok.shape), np.nan, np.float32); g = np.isfinite(n).all(-1) & ok; p = a[g]; q = n[g]
    for e, t in enumerate(T):
        w = np.rint(p + q * t).astype(int); v = np.full(len(w), np.nan, np.float32); u, r = np.unique((w // 512) @ (1 << 20, 1 << 10, 1), return_inverse=True)
        for i, c in enumerate(u):
            f = f"{R_}/{c >> 20}.{c >> 10 & 1023}.{c & 1023}"
            if os.path.exists(f): s = r == i; v[s] = np.memmap(f, np.uint8, "r", shape=(512, 512, 512))[tuple((w[s] % 512).T)]
        o[e][g] = v
    return o
def one(d):
    a = np.stack([tifffile.imread(f"{d}/surface/{c}.tif").astype(np.float64) for c in "zyx"], -1); ok = (a != -1).all(-1); a[~ok] = np.nan; n = normals(a); side = json.load(open(d + "/geometry/lattice.json"))["written_side"]; f = tifffile.imread(d + "/geometry/face_offset.tif") * side
    k = ok & np.isfinite(f) & np.isfinite(n).all(-1); L = np.zeros(ok.shape, np.uint8); L[k] = look(a[k] + n[k] * (side * f[k])[:, None]); H = np.zeros((len(K), 2, 1021), np.int64)
    if not (L > 0).any(): return d, H
    pr = profile(a, n, ok)[::side]; c = np.rint(np.nan_to_num(f)).astype(int) - int(T[0] if side == 1 else -T[-1]); i, j = np.indices(ok.shape); V = {z: sum(pr[np.clip(c + z + t, 0, len(T) - 1), i, j] for t in (-2, -1, 0, 1)) for z in ZS}
    for x, (w, z) in enumerate(K):
        v, l, g = (V[z], L, k) if w == "n" else (V[0], np.roll(L, z, (0, 1)), k & np.roll(k, z, (0, 1)))
        if w == "s": m = np.ones(ok.shape, bool); m[slice(0, z[0]) if z[0] > 0 else slice(z[0] or 0, None) if z[0] else slice(0, 0)] = False; m[:, slice(0, z[1]) if z[1] > 0 else slice(z[1], None) if z[1] else slice(0, 0)] = False; g = g & m
        for e, u in enumerate((g & (l > 2) & np.isfinite(v), g & (l == 1) & np.isfinite(v))): H[x, e] += np.bincount(np.clip(np.rint(v[u]), 0, 1020).astype(int), minlength=1021)
    return d, H
def auc(h): i, b = h.astype(float); return ((np.cumsum(b) - b / 2) * i).sum() / max(i.sum() * b.sum(), 1) if i.sum() and b.sum() else np.nan
if __name__ == "__main__":
    R = {}; os.makedirs(R_); Q = [tuple(map(int, l.split("/"))) for l in open(B).read().split()]
    with ThreadPoolExecutor(6) as e: list(e.map(raw, [k for k in Q if os.path.exists(f"{M}/c/%d/%d/%d" % k)]))
    print("unpacked", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("J", 24))) as e:
        for d, h in e.map(one, sorted(glob.glob(G + "/*"))): s = os.path.basename(d).split("-")[0]; R[s] = R.get(s, 0) + h; R["all"] = R.get("all", 0) + h
    shutil.rmtree(R_)
    with open(O, "w") as fo:
        for l in [["map", "segment", "ink", "blank"] + [f"n{z:+d}" for z in ZS] + ["up", "down", "right", "left"]] + [[N, s, h[5, 0].sum(), h[5, 1].sum()] + ["%.3f" % auc(q) for q in h] for s, h in R.items()]: t = "\t".join(map(str, l)); print(t); fo.write(t + "\n")
