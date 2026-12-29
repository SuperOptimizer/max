"""fresh.py S UM [OUT]: what ground of the strip counted anew (lay/s) the published one (old/m, from oldmap.sh) does not have. A node followed in the new strip (geo/S/g0.u8, less what geocheck
marked impossible) is there already when the old strip has a followed node within 8 voxels of it in the scroll (neighbouring sheets lie 10 and more apart, neighbouring nodes of one sheet 8).
Looked up on every fourth row and column. OUT.u8: 0 no ground, 1 there already, 2 new, one byte per 4 x 4 nodes; OUT.tsv: windows of 512 x 512 nodes of the new strip with 1 cm2 and more of new
ground, a tenth of the new area drawn by lot (seed 813) marked "lot", so that ink is read there before it is read everywhere."""
import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
S, um = sys.argv[1], float(sys.argv[2]); D = f"/root/{S}"; O = sys.argv[3] if len(sys.argv) > 3 else D + "/lay/fresh"; h, w = map(int, open(D + "/lay/s.txt").read().split()[:2]); q = 4; cm = (8e-3 * um) ** 2 / 100
L = lambda f, t, s: np.memmap(f, t, "r", shape=s); X = L(D + "/lay/s.xyz.f4", "<f4", (h, w, 3)); G = L(f"/root/geo/{S}/g0.u8", "u1", (h, w)); I = L(D + "/lay/s.imp.u8", "u1", (h, w)); A = np.load(D + "/old/m.xyz.npy", mmap_mode="r"); B = np.load(D + "/old/m.g.npy", mmap_mode="r")
def one(a):
    N = np.array(X[::q, ::q][:, a[0]:a[1]]); g = (G[::q, ::q][:, a[0]:a[1]] > 1) & (I[::q, ::q][:, a[0]:a[1]] == 0); o = np.zeros(g.shape, "u1"); P = N[g] * 2 - .5
    if len(P):
        lo, hi = P.min(0) - 9, P.max(0) + 9; Q = []
        for c in range(0, A.shape[1], 4096):
            m = B[:, c:c + 4096] > 1; V = A[:, c:c + 4096][m] * 2 - .5; Q.append(V[((V > lo) & (V < hi)).all(1)])
        T = cKDTree(np.concatenate(Q), balanced_tree=False, compact_nodes=False); d, _ = T.query(P, distance_upper_bound=8.); o[g] = np.where(np.isfinite(d), 1, 2)
    return a, o
if __name__ == "__main__":
    W = len(range(0, w, q)); H = len(range(0, h, q)); F = np.zeros((H, W), "u1"); st = 1280
    with ProcessPoolExecutor(int(os.environ.get("NP", "10"))) as p:
        for (a, b), o in p.map(one, [(a, min(a + st, W)) for a in range(0, W, st)]): F[:, a:b] = o
    F.tofile(O + ".u8"); n = 512 // q; R = []; k = q * q * cm; Z = np.asarray(X[::q, ::q, 0]) * 2 - .5
    for r in range(0, H, n):
        for c in range(0, W, n):
            f = F[r:r + n, c:c + n]; m = f == 2; v = m.sum() * k
            if v >= 1: z = Z[r:r + n, c:c + n][m]; R.append([r * q, c * q, round(float(v), 2), round(float((f == 1).sum() * k), 2), int(z.min()), int(z.max())])
    tot = sum(r[2] for r in R); lot = np.random.default_rng(813).permutation(len(R)); s = 0; pick = set()
    for i in lot:
        if s >= tot / 10: break
        pick.add(int(i)); s += R[i][2]
    with open(O + ".tsv", "w") as f:
        f.write("row\tcolumn\tnew_cm2\tthere_already_cm2\tz_from\tz_to\tdrawn\n"); [f.write("\t".join(map(str, r)) + ("\tlot\n" if i in pick else "\t\n")) for i, r in enumerate(R)]
    print(f"{S}: followed and possible {(F > 0).sum() * k:.0f} cm2, of it new {(F == 2).sum() * k:.0f}; {len(R)} windows of 512 x 512 nodes hold {tot:.0f} of it, {len(pick)} of them drawn by lot with {s:.0f} cm2; by metre from the core", [round(float((F[:, a:a + int(1e6 / 8 / um / q)] == 2).sum() * k)) for a in range(0, W, int(1e6 / 8 / um / q))], flush=True)
