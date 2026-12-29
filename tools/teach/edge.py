"""edge.py SHEETS CT.zarr/LEVEL UM ORDERS.tsv LABELS-c8.zarr OUT-edge-c8.zarr [--jobs N (8)]: how clear the face is under a volume made from sheets (soft3d.py), kept beside it, so that a trainer can choose its threshold when it loads: a block of 8^3 voxels a value, the grid, chunks and codec of LABELS-c8:
u8, the fall in grey levels from papyrus to air at the face (stripseg.py: over 3 voxels, along the outward normal, smoothed over 1.5 nodes), the mean over a sheet's nodes in the block, the least where several sheets meet; 1 to 14 cannot be (soft3d.py asks for over 15), 0: no face. Blocks that LABELS-c8 marks and no face node falls into take the
value of the nearest within 2 blocks, else 0. To use it: a labelled voxel stays if its block's value is over the threshold. What texture inside a sheet reaches at 99% (lab/texture.py): 28 on the 8.139 um scan of PHerc1585p, 38 on PHerc0172's 7.91 um."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numcodecs import Zstd
from scipy import ndimage as ndi
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import stripseg
from stripface import normals, profile
from sheetrender import mesh, UMP
a = sys.argv[1:]; J = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 8; S, CT, UM, F, L, O = a[:6]; UM = float(UM); OD = dict(l.split("\t")[:2] for l in open(F).read().split("\n")[1:] if l)
def lat(g, y, x): return ndi.map_coordinates(g, [y, x], order=1, mode="nearest")
def one(k):
    side = -1 if OD[k] == "rev" else 1; m = mesh(f"{S}/{k}").astype(np.float64); px = 1 / json.load(open(f"{S}/{k}/meta.json"))["scale"][0] * UM / UMP; h, w = int(m.shape[0] * px) // 4, int(m.shape[1] * px) // 4
    y, x = np.meshgrid((np.arange(h) * 4 + 1.5) / px, (np.arange(w) * 4 + 1.5) / px, indexing="ij"); ok = lat(np.isfinite(m[..., 0]).astype(np.float32), y, x) > .999; mm = np.nan_to_num(m); c = np.stack([lat(mm[..., i], y, x) for i in range(3)], -1); c[~ok] = np.nan
    pr0 = profile(CT, c, normals(c), ok); stripseg.profile = lambda *a: pr0; n, f, _, _, st = stripseg.geometry(CT, c, ok, side); pr = pr0[::side]; v = ok.astype(np.float32); W = np.maximum(ndi.gaussian_filter(v, 1.5), .05); s = np.stack([ndi.gaussian_filter(p * v, 1.5) / W for p in pr]); d = np.full(s.shape, -1e3, np.float32); d[2:-2] = (s[1:-3] + s[:-4]) / 2 - (s[3:-1] + s[4:]) / 2
    i, j = np.nonzero(st & np.isfinite(f)); K = np.rint(f[i, j]).astype(int) + 24; e = np.max([d[np.clip(K + t, 2, 46), i, j] for t in (-1, 0, 1)], 0); p = np.floor((c[i, j] + n[i, j] * side * f[i, j][:, None]) / 8).astype(np.int64); u, r = np.unique(p, axis=0, return_inverse=True); r = r.ravel()
    return k, u, np.clip(np.rint(np.bincount(r, e) / np.bincount(r)), 15, 255).astype(np.uint8)
if __name__ == "__main__":
    M = json.load(open(L + "/.zarray")); B = np.array(M["chunks"]); E = {}
    with ProcessPoolExecutor(J) as e:
        for k, u, v in e.map(one, [k for k in OD if OD[k] in ("fwd", "rev")]):
            q = u // B
            for t in np.unique(q, axis=0): g = (q == t).all(1); A = E.setdefault(tuple(int(z) for z in t), np.full(tuple(B), 255, np.uint8)); p = tuple((u[g] - t * B).T); A[p] = np.minimum(A[p], np.minimum(v[g], 254))
            print(k, len(u), "blocks, median", int(np.median(v)), flush=True)
    os.makedirs(O); json.dump(M, open(O + "/.zarray", "w")); n = np.zeros(4, int); H = np.zeros(256, int)
    for f in os.listdir(L):
        if f[0] == ".": continue
        t = tuple(int(z) for z in f.split(".")); l = np.frombuffer(Zstd().decode(open(f"{L}/{f}", "rb").read()), np.uint8).reshape(B) > 0; P = np.zeros(B + 4, np.uint8)
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    A = E.get((t[0] + dz, t[1] + dy, t[2] + dx))
                    if A is None: continue
                    dst, src = zip(*[(slice(0, 2), slice(-2, None)) if o < 0 else (slice(-2, None), slice(0, 2)) if o > 0 else (slice(2, -2), slice(None)) for o in (dz, dy, dx)]); P[dst] = np.where(A[src] == 255, 0, A[src])
        dist, idx = ndi.distance_transform_edt(P == 0, return_indices=True); N = np.where(dist <= 2, P[tuple(idx)], 0)[2:-2, 2:-2, 2:-2]; o = np.where(l, N, 0).astype(np.uint8); n += int(l.sum()), int((l & (P[2:-2, 2:-2, 2:-2] > 0)).sum()), int((o > 0).sum()), 1; H += np.bincount(o[o > 0], minlength=256); open(f"{O}/{f}", "wb").write(Zstd(5).encode(o.tobytes()))
    c = H.cumsum() / max(H.sum(), 1); print(os.path.basename(O), "labelled blocks %d, with a face node %d, with a value %d;" % tuple(n[:3]), "share of them under 20 25 30 35 40 50:", *("%.3f" % c[t - 1] for t in (20, 25, 30, 35, 40, 50)))
