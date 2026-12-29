"""stripmap.py NEW OLD OUT.npz [STEP 4]: two laid strips of one scroll, both in the same scan's voxels (O.xyz.f4, .g.u8, .txt): for every STEP-th node of NEW with papyrus followed (grade 2, 3) the place on OLD that lies on the same sheet: row, col (float32, in OLD's nodes; nan: none), off (cells of 2 voxels along the sheet's normal). A pixel map read on OLD is moved by sampling it there.
Same sheet: within 2.5 cells along the normal (sheets lie 5 cells and more apart) and 2 nodes in the sheet; OLD's node itself must be followed papyrus. Prints how much is found, the share of steps along NEW that step by the same on OLD, and columns old to new by the metre"""
import sys, numpy as np
from scipy.spatial import cKDTree
N, O, F = sys.argv[1:4]; ST = int(sys.argv[4]) if len(sys.argv) > 4 else 4
def strip(p): h, w = map(int, open(p + ".txt").read().split()[:2]); return h, w, np.memmap(p + ".xyz.f4", "f4", "r", shape=(h, w, 3)), np.memmap(p + ".g.u8", "u1", "r", shape=(h, w))
h, w, X, G = strip(N); H, W, Y, K = strip(O); s = np.s_[::2, ::2]; k = np.argwhere(np.asarray(K[s]) >= 2).astype("i4") * 2; k = k[(k[:, 0] > 0) & (k[:, 1] > 0) & (k[:, 0] < H - 1) & (k[:, 1] < W - 1)]; p = Y[k[:, 0], k[:, 1]]; g = np.isfinite(p[:, 0]); k, p = k[g], p[g]
du = (Y[k[:, 0], k[:, 1] + 1] - Y[k[:, 0], k[:, 1] - 1]) / 2; dv = (Y[k[:, 0] + 1, k[:, 1]] - Y[k[:, 0] - 1, k[:, 1]]) / 2; g = np.isfinite(du[:, 0]) & np.isfinite(dv[:, 0]); k, p, du, dv = k[g], p[g], du[g], dv[g]; print(len(k), "nodes of the old strip", flush=True)
hn, wn = -(-h // ST), -(-w // ST); R, C, D = (np.full((hn, wn), np.nan, "f4") for _ in range(3)); q = np.argwhere(np.asarray(G[::ST, ::ST]) >= 2); x = X[q[:, 0] * ST, q[:, 1] * ST]; g = np.isfinite(x[:, 0]); q, x = q[g], x[g]
o = np.argsort(p[:, 0], kind="stable"); k, p, du, dv = k[o], p[o], du[o], dv[o]; z = np.arange(np.nanmin(x[:, 0]), np.nanmax(x[:, 0]) + 1, 200.)   # slabs of z: small trees
for a in z:
    i = np.flatnonzero((x[:, 0] >= a) & (x[:, 0] < a + 200)); lo, hi = np.searchsorted(p[:, 0], (a - 15, a + 215))
    if not len(i) or hi - lo < 9: continue
    d, j = cKDTree(p[lo:hi]).query(x[i], k=8, distance_upper_bound=14, workers=-1); ok = np.isfinite(d); j = np.where(ok, j, 0) + lo; e = x[i][:, None] - p[j]; u, v = du[j], dv[j]; n = np.cross(u, v); n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9); f = (e * n).sum(2)
    uu, vv, uv, eu, ev = (u * u).sum(2), (v * v).sum(2), (u * v).sum(2), (e * u).sum(2), (e * v).sum(2); t = np.maximum(uu * vv - uv * uv, 1e-9); cu, cv = (eu * vv - ev * uv) / t, (ev * uu - eu * uv) / t; ok &= (abs(f) < 2.5) & (abs(cu) < 2) & (abs(cv) < 2); m = np.where(ok, abs(f) + .3 * np.hypot(cu, cv), 1e9); b = m.argmin(1); r = np.arange(len(i)); g = ok[r, b]; b, r = b[g], r[g]; y = q[i[g]]
    R[y[:, 0], y[:, 1]] = k[j[r, b], 0] + cv[r, b]; C[y[:, 0], y[:, 1]] = k[j[r, b], 1] + cu[r, b]; D[y[:, 0], y[:, 1]] = f[r, b]
np.savez_compressed(F, row=R, col=C, off=D.astype("f2"), step=ST, new=np.array([h, w]), old=np.array([H, W])); g = np.isfinite(C); print(f"found on the old strip: {g.sum() / len(q):.3f} of the new one's followed papyrus; off along the normal, cells: median {np.nanmedian(abs(D)):.2f}, 90 % {np.nanquantile(abs(D), .9):.2f}")
for nm, a, b in (("along", C[:, 1:] - C[:, :-1], R[:, 1:] - R[:, :-1]), ("up", R[1:] - R[:-1], C[1:] - C[:-1])): f = np.isfinite(a); bad = (abs(a[f] - ST) > 4) | (abs(b[f]) > 4); print(f"steps {nm}: {f.sum()}, on the old strip another place than beside: {bad.mean():.4f}")
for c in range(0, wn, max(1, round(1000 / (ST * .0749)))): f = C[:, c:c + 40]; f = f[np.isfinite(f)]; len(f) and print(f"new column {c * ST}: old {np.median(f):.0f} (10 to 90 %: {np.quantile(f, .1):.0f} to {np.quantile(f, .9):.0f})")
