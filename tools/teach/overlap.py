"""overlap.py UM MESHDIR LABELS.zarr OUT.tsv [FIT.zarr/0]: public segments of one scan: how much papyrus they share, and where labels we have lie on them. A node of A counts as on B when B's nearest node is within 24 voxels and lies within 8 of A along B's normal (other wraps are further). LABELS (v = 0 unknown, 2 blank by place):
a node is labelled when a written-face voxel (not 0, not 2) lies within 8 voxels of it along its normal. In the order given by size the shared papyrus counts for the first. FIT: the CT; 40 places of 9 x 9 nodes a segment, evenly spread: the offset along the normal (-24 to 24) at which the mean CT is highest.
Prints cm2 of each, new papyrus in order, labelled; OUT: per segment and block of 100 x 100 nodes the labelled ink and blank cm2."""
import glob, json, os, sys
import numpy as np, tifffile
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from numcodecs import Zstd
UM, D, V, O = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]; CT = sys.argv[5] if len(sys.argv) > 5 else None; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def mesh(s):
    m = np.stack([tifffile.imread(f"{D}/{s}/{c}.tif") for c in "zyx"], -1).astype(np.float64); g = (m > 0).all(-1); m[~g] = np.nan; a = np.gradient(m, axis=0); b = np.gradient(m, axis=1); n = np.cross(a, b); A = np.linalg.norm(n, axis=-1); n /= np.maximum(A, 1e-9)[..., None]; ok = np.isfinite(n).all(-1) & g; return m, n, np.where(ok, A, 0), ok
def labelled(s):
    m, n, A, ok = mesh(s); P, N = m[ok], n[ok]; r = np.zeros(len(P), np.uint8); K = {}
    for t in range(-8, 9):
        q = np.rint(P + N * t).astype(int); c = q // 128; u, i = np.unique(c, axis=0, return_inverse=True); i = i.ravel(); o = np.argsort(i, kind="stable"); e = np.searchsorted(i[o], np.arange(len(u) + 1))
        for j, k in enumerate(map(tuple, u)):
            f = f"{V}/%d.%d.%d" % k
            if k not in K: K[k] = np.frombuffer(Zstd().decode(open(f, "rb").read()), np.uint8).reshape((128,) * 3) if os.path.exists(f) else None
            if K[k] is None: continue
            w = o[e[j]:e[j + 1]]; x = q[w] - np.array(k) * 128; v = K[k][tuple(x.T)]; r[w] = np.maximum(r[w], np.where(v > 128, 2, np.where((v > 0) & (v != 2), 1, 0)))
    z = np.zeros(ok.shape, np.uint8); z[ok] = r; return z, A * (UM * 1e-4) ** 2
def fit(s):
    from zr import read
    m, n, A, ok = mesh(s); H, W = ok.shape; R = []; g = int(np.ceil((40 * W / H / .8) ** .5)); h = int(np.ceil(g * H / W)) + 1
    for y in np.linspace(8, H - 9, h).astype(int):
        for x in np.linspace(8, W - 9, g).astype(int):
            w = np.s_[y - 4:y + 5, x - 4:x + 5]
            if not ok[w].all(): continue
            p = m[w].reshape(-1, 3)[:, None] + n[w].reshape(-1, 3)[:, None] * np.arange(-24, 25)[None, :, None]; lo = np.floor(p.min((0, 1))).astype(int) - 1; hi = np.ceil(p.max((0, 1))).astype(int) + 2; v = read(CT, *map(int, lo), *map(int, hi - lo)).astype(np.float32); R.append(ndi.map_coordinates(v, (p - lo).reshape(-1, 3).T, order=1).reshape(81, 49).mean(0))
    return s, np.array(R)
if __name__ == "__main__":
    S = sorted(os.listdir(D)); M = {s: mesh(s) for s in S}; cm = {s: M[s][2].sum() * (UM * 1e-4) ** 2 for s in S}; S.sort(key=lambda s: -cm[s]); T = {s: cKDTree(M[s][0][M[s][3]]) for s in S}; on = {}
    for a in S:
        for b in S:
            if a == b: continue
            m, n, A, ok = M[a]; d, i = T[b].query(m[ok], distance_upper_bound=24, workers=16); g = np.isfinite(d); q = M[b][0][M[b][3]][i[g]]; nb = M[b][1][M[b][3]][i[g]]; h = np.zeros(ok.sum(), bool); h[np.flatnonzero(g)] = np.abs(((m[ok][g] - q) * nb).sum(-1)) <= 8; z = np.zeros(ok.shape, bool); z[ok] = h; on[a, b] = z
    with ProcessPoolExecutor(9) as e: L = dict(zip(S, e.map(labelled, S)))
    f = open(O, "w", newline="\n"); f.write("segment\trow\tcol\tink_cm2\tblank_cm2\n"); done = []; tot = 0
    for s in S:
        z, A = L[s]; sh = np.zeros(z.shape, bool)
        for b in done: sh |= on[s, b]
        done.append(s); new = A[~sh].sum(); tot += new; print(s[:14], s[-9:], "%.0f cm2, new %.0f; labelled: ink %.2f, blank %.2f cm2 | shared with" % (cm[s], new, A[z == 2].sum(), A[z == 1].sum()), " ".join("%s:%.0f" % (b[-9:-8], (A * on[s, b]).sum()) for b in S if b != s and (A * on[s, b]).sum() >= 1))
        for y in range(0, z.shape[0], 100):
            for x in range(0, z.shape[1], 100):
                w = np.s_[y:y + 100, x:x + 100]; i, b = A[w][z[w] == 2].sum(), A[w][z[w] == 1].sum()
                if i + b > 0: f.write("%s\t%d\t%d\t%.3f\t%.3f\n" % (s, y, x, i, b))
    print("papyrus counted once: %.0f cm2" % tot)
    if CT:
        with ProcessPoolExecutor(9) as e:
            for s, R in e.map(fit, S[:2] if "--two" in sys.argv else S): k = R.argmax(1) - 24; print(s[-9:], len(R), "places; offset of the brightest layer, voxels: 10/50/90%", np.percentile(k, (10, 50, 90)), "within 6 of the mesh %.2f; mean CT by offset" % np.mean(np.abs(k) <= 6), " ".join("%d:%.0f" % (t, R.mean(0)[t + 24]) for t in range(-24, 25, 4)))
