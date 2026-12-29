"""holdfine.py MAP R C0-C1[,C0-C1..] LABELS.zarr ..: takes the labels of whole turns of an unwrapped scroll (map columns, all rows) out of label volumes, for good: cubes of 4 voxels that the sheet passes within R voxels (5) along its normal. MAP: unroll.map (its parts one after another).
Why not turnhold.py's boxes: those are cubes of 16 voxels within 16 of the sheet; on PHerc0211 the next turns lie 15 voxels off in places, and in the arm of 27 December they lost their labels too (three of four neighbour runs kept 0 to 15 %). turnhold.py still draws the turns by lot.
LABELS: zarr v2, u8, 128^3, zstd, on the scan's voxels; AFFINE="12 numbers" (scan voxel -> its voxel) if it lies on another grid; a -c8 beside it is made to fit. JOBS (12). Prints what share of the face went"""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, numcodecs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from turnhold import ground
K3 = np.array([1 << 40, 1 << 20, 1])
def cells(X, g, S, R, M):   # the cubes of 4 that the runs S pass, as one number each
    K = np.zeros(0, np.int64)
    for a, b in S:
        x = X[:, a:b + 2].astype("f8"); G = (g[:, a:b + 2] >= 1) & np.isfinite(x[..., 0]); n = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        r, c = np.nonzero(G[:-1, :-1] & G[1:, :-1] & G[:-1, 1:] & G[1:, 1:] & np.isfinite(n[:-1, :-1]).all(-1)); L = [K]
        for u in (.125, .375, .625, .875):   # (the nodes lie 8 voxels apart: a point every 2)
            for v in (.125, .375, .625, .875):
                p = (x[r, c] * (1 - u) + x[r + 1, c] * u) * (1 - v) + (x[r, c + 1] * (1 - u) + x[r + 1, c + 1] * u) * v
                for o in np.arange(-R, R + .1, 2): q = p + o * n[r, c]; q = q if M is None else q @ M[:, :3].T + M[:, 3]; L.append(np.unique(np.floor((q + .5) / 4).astype(np.int64) @ K3))
        K = np.unique(np.concatenate(L))
    return K
def one(j):
    f, w, z = j; C = numcodecs.get_codec(z); v = np.frombuffer(C.decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128).copy(); B = np.zeros((32,) * 3, bool); B[tuple(w.T)] = True; B = np.kron(B, np.ones((4,) * 3, bool)); k = (v > 0) & (v != 2); n = k.sum(), (k & B).sum(), (k & B & (v > 128)).sum(); v[B] = 0
    if v.any(): open(f + ".t", "wb").write(C.encode(v.tobytes())); os.replace(f + ".t", f)
    else: os.remove(f)
    return n, v.reshape(16, 8, 16, 8, 16, 8).max((1, 3, 5))
if __name__ == "__main__":
    F, R, S, V = sys.argv[1], float(sys.argv[2]), [tuple(map(int, s.split("-"))) for s in sys.argv[3].split(",")], sys.argv[4:]; X, g = ground(F); M = np.array(os.environ["AFFINE"].split(), float).reshape(3, 4) if "AFFINE" in os.environ else None
    K = cells(X, g, S, R, M); c = np.stack([K >> 40, K >> 20 & 0xfffff, K & 0xfffff], 1); key = c // 32 @ K3; o = np.argsort(key, kind="stable"); s = np.r_[np.unique(key[o], return_index=True)[1], len(o)]; D = {tuple(c[o[a]] // 32): c[o[a:b]] % 32 for a, b in zip(s[:-1], s[1:])}
    for z in V:
        m = json.load(open(z + "/.zarray")); assert m["chunks"] == [128] * 3 and m["dtype"] == "|u1" and m["fill_value"] == 0; e = m.get("dimension_separator", "."); J = [(z + "/" + e.join(map(str, k)), w, m["compressor"], k) for k, w in D.items()]; J = [j for j in J if os.path.exists(j[0])]
        with ProcessPoolExecutor(int(os.environ.get("JOBS", "12"))) as x: A = list(x.map(one, [j[:3] for j in J], chunksize=8))
        n = np.array([a[0] for a in A]).reshape(-1, 3).sum(0); C8 = z[:-5] + "-c8.zarr"
        if os.path.exists(C8 + "/.zarray"):
            Z8 = numcodecs.get_codec(json.load(open(C8 + "/.zarray"))["compressor"]); T = {}
            for j, a in zip(J, A): T.setdefault(tuple(int(i) // 8 for i in j[3]), []).append((j[3], a[1]))
            for k, L in T.items():
                f = C8 + "/" + e.join(map(str, k))
                if not os.path.exists(f): continue
                v = np.frombuffer(Z8.decode(open(f, "rb").read()), np.uint8).reshape(128, 128, 128).copy()
                for q, a in L: q = [int(i) % 8 * 16 for i in q]; v[q[0]:q[0] + 16, q[1]:q[1] + 16, q[2]:q[2] + 16] = a
                open(f + ".t", "wb").write(Z8.encode(v.tobytes())); os.replace(f + ".t", f)
        print("%s: %d chunks; taken out %.3f of their face, %d voxels (%d of them over .5)" % (os.path.basename(z), len(J), n[1] / max(n[0], 1), n[1], n[2]), flush=True)
