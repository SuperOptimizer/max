"""blankvol.py VOL.zarr POINTS.npz OUT.zarr [--only] [--hold N,N] [-r 6]: a label volume (pieces of 128^3 on the scan's grid, 0 unknown, 2 blank by its place, else 1 + 254 p; zstd) without its doubtful ground: voxels within R voxels of a point marked `dark`, or of a column named in --hold, become 0 (unknown), those that are blank by their place too. --only: and nothing stays but what lies within R voxels of the file's other points. POINTS: zyx (the strip's points, 8 voxels apart), col (column of writing, 0 none), dark. A voxel goes with its nearest point (within R + 4), so the next turn, 13 voxels off, is left alone. OUT gets VOL's .zarray and .zattrs; OUT-c8.zarr is made anew (blocks of 8, as tools/soft3d.py)"""
import itertools, json, os, sys
import numpy as np
from numcodecs import Zstd
from scipy.spatial import cKDTree
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/.."); from labels3d import write
def main():
    A = sys.argv; V, P, O = A[1:4]; opt = lambda k, d: A[A.index(k) + 1] if k in A else d; R, ONLY = float(opt("-r", "6")), "--only" in A; HO = [int(v) for v in opt("--hold", "").split(",") if v]
    q = np.load(P); p = q["zyx"]; out = (q["dark"] > 0) | np.isin(q["col"], HO); J = json.load(open(V + "/.zarray")); B = J["chunks"][0]; Z = Zstd(5); os.makedirs(O); D = {}; T = np.zeros(4, np.int64)
    for f in (".zarray", ".zattrs"):
        if os.path.exists(f"{V}/{f}"): open(f"{O}/{f}", "wb").write(open(f"{V}/{f}", "rb").read())
    G = [s // B + 3 for s in J["shape"]]; cell = lambda u: ((u[..., 0] + 1) * G[1] + u[..., 1] + 1) * G[2] + u[..., 2] + 1   # the points, sorted by the piece they lie in
    f = cell((p // B).astype(np.int64)); o = np.argsort(f, kind="stable"); n, a = np.unique(f[o], return_index=True); at = dict(zip(n.tolist(), zip(a.tolist(), a[1:].tolist() + [len(o)])))
    for c in sorted(f for f in os.listdir(V) if f[0] != "."):
        u = np.array([int(v) for v in c.split(".")]); a = np.frombuffer(Z.decode(open(f"{V}/{c}", "rb").read()), np.uint8).copy(); i = np.flatnonzero(a); T[0] += (a > 2).sum() + (a == 1).sum()
        k = [o[slice(*at[m])] for e in itertools.product((-1, 0, 1), repeat=3) if (m := int(cell(u + e))) in at]; k = np.concatenate(k) if k else np.zeros(0, int); k = k[((p[k] > u * B - R - 5) & (p[k] < u * B + B + R + 5)).all(1)]
        if len(k):
            d, j = cKDTree(p[k].astype(np.float32)).query(np.stack(np.unravel_index(i, (B,) * 3), 1) + u * B, distance_upper_bound=R + 4); near = np.isfinite(d); bad = np.zeros(len(i), bool); bad[near] = out[k][j[near]]
            if ONLY: bad |= ~near
        else: bad = np.full(len(i), ONLY)
        a[i[bad]] = 0; T[1] += (a > 2).sum() + (a == 1).sum(); T[2] += (a > 128).sum()
        if a.any(): open(f"{O}/{c}", "wb").write(Z.encode(a.tobytes())); D.setdefault(tuple(int(v) for v in u // 8), np.zeros((B,) * 3, np.uint8))[tuple(slice(16 * (v % 8), 16 * (v % 8) + 16) for v in u)] = a.reshape(16, 8, 16, 8, 16, 8).max(5).max(3).max(1); T[3] += 1
    write(O[:-5] + "-c8.zarr", [(s + 7) // 8 for s in J["shape"]], D, B); print(f"voxels at the face: {T[0]} before, {T[1]} after, of these {T[2]} over .5; {T[3]} pieces")
if __name__ == "__main__": main()
