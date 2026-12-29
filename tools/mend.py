"""mend.py: a laid strip's layer "mend" (src/mend.c; docs/fibre.md, 13), for every program that reads a strip: how far each node moves along its normal so that the surface lies in its sheet.
  shift(b): the i1 layer -> voxels, outwards from the scroll's middle plus.   limit(b): where the pull ran into its limit of 4 voxels.   mended(X, b, um8=8, off, mid): places z y x moved by it; X in voxels, a node every 8 voxels, nan: nothing; give a rim of 4 nodes, where there is one, or the normals at the rim are one-sided
  mend.py tell O [NODES 1335]: nodes at the limit and nodes moved by over a voxel, by stretches of NODES columns (1335: 10 cm at 9.362 um)
  mend.py put O NEW: NEW.xyz.f4, the strip with its layer added (O.xyz.f4 and O.txt as mend.c reads them)"""
import sys, numpy as np
def shift(b): b = np.asarray(b).astype("f4"); return np.where(abs(b) > 63, b - 63 * np.sign(b), b) / 16
def limit(b): return abs(np.asarray(b).astype("i2")) > 63
def normals(X, mid=None):
    """as mend.c takes them: positions smoothed over 5 x 5 nodes, outwards from MID (y, x; without it the middle of what is given, which must then go round the scroll)"""
    from scipy.ndimage import uniform_filter; k = np.isfinite(X[..., 0]); q = np.maximum(uniform_filter(k.astype("f4"), 5), 1e-3); Y = np.stack([uniform_filter(np.where(k, X[..., i], 0), 5) / q for i in range(3)], -1); N = np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1)); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6); R = X[..., 1:] - (np.nanmean(X[..., 1:], (0, 1)) if mid is None else np.asarray(mid)); return (N * np.sign(np.nanmedian((N[..., 1:] * R).sum(-1)))).astype("f4")
def mended(X, b, mid=None): return X + normals(X, mid) * shift(b)[..., None]
if __name__ == "__main__":
    O = sys.argv[2]; h, w = map(int, open(O + ".txt").read().split()[:2]); B = np.memmap(O + ".mend.i1", "i1", "r", shape=(h, w)); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3))
    if sys.argv[1] == "tell":
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 1335; print("columns\tnodes\tat the limit\tover a voxel")
        for a in range(0, w, n): k = np.isfinite(X[:, a:a + n, 0]); b = np.asarray(B[:, a:a + n])[k]; print(f"{a}-{min(a + n, w) - 1}\t{k.sum()}" + (f"\t{limit(b).mean():.4f}\t{(abs(shift(b)) > 1).mean():.3f}" if k.any() else "\t\t"))
    if sys.argv[1] == "put":
        q = np.asarray(X[::16, ::16]) * 2 - .5; mid = np.nanmean(q[..., 1:], (0, 1)); Y = np.memmap(sys.argv[3] + ".xyz.f4", "f4", "w+", shape=(h, w, 3))
        for a in range(0, w, 2048): i, j = max(a - 8, 0), min(a + 2056, w); e = min(a + 2048, w); Y[:, a:e] = ((mended(np.asarray(X[:, i:j]) * 2 - .5, B[:, i:j], mid) + .5) / 2)[:, a - i:e - i]
        Y.flush()
