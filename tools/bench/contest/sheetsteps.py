"""sheetsteps.py A B UMB [UM 7.91]: the sheets of laying A (/root/A/sheets, sheetcut.py) held against ALL ground of laying B (/root/B/lay), pieces under 1 cm2 with it: how much of A lies within 8 voxels of ground that B laid, and followed; and whether steps of six nodes within a sheet of A stay steps in B or jump there (over 24 nodes): then one of the two joins what the other keeps apart"""
import sys, glob, numpy as np
from scipy.spatial import cKDTree
from PIL import Image
A, B = sys.argv[1:3]; U = np.loadtxt(sys.argv[3]); a1 = (8e-4 * float(sys.argv[4] if len(sys.argv) > 4 else 7.91)) ** 2
T = open(f"/root/{B}/lay/s.txt").read().split(); h, w = int(T[0]), int(T[1]); g = np.fromfile(f"/root/{B}/lay/s.g.u8", "u1").reshape(h, w); X = np.memmap(f"/root/{B}/lay/s.xyz.f4", "f4", "r", shape=(h, w, 3))
r, c = np.nonzero(g > 0); P = np.asarray(X)[r, c] * 2 - .5; ok = np.isfinite(P[:, 0]); r, c, P = r[ok], c[ok], P[ok]; G = g[r, c]; tree = cKDTree(P, balanced_tree=False, compact_nodes=False); known = np.flatnonzero(G >= 2); tk = cKDTree(P[known], balanced_tree=False, compact_nodes=False)
tot = np.zeros(3); jumps = np.zeros(2); rows = []; side = np.zeros((40, 2))
for d in sorted(glob.glob(f"/root/{A}/sheets/s[0-9]*/")):
    v = np.stack([np.asarray(Image.open(d + e + ".tif")) for e in "zyx"], -1); m = v[..., 0] > 0; p = v[m]
    da, ia = tree.query(p, distance_upper_bound=8, workers=8); dk, ik = tk.query(p, distance_upper_bound=8, workers=8); a = np.isfinite(da); k = np.isfinite(dk); n = len(p); tot += n, a.sum(), k.sum()
    # does a step of six nodes in A stay a step of some six nodes in B?
    R = np.full(m.shape, -1, "i4"); C = R.copy(); R[m] = np.where(k, r[known[np.where(k, ik, 0)]], -1); C[m] = np.where(k, c[known[np.where(k, ik, 0)]], -1)
    j = 0; t = 0
    for ax in (0, 1):
        s1 = (slice(None, -6), slice(None)) if ax == 0 else (slice(None), slice(None, -6)); s2 = (slice(6, None), slice(None)) if ax == 0 else (slice(None), slice(6, None)); e = (R[s1] >= 0) & (R[s2] >= 0); q = np.hypot(R[s1] - R[s2], C[s1] - C[s2])[e]; t += e.sum(); j += (q > 24).sum()
    jumps += t, j; rows.append((d.split("/")[-2], n * a1, a.mean(), k.mean(), j / max(t, 1)))
    ang = np.arctan2(p[:, 1] - np.interp(p[:, 0], U[:, 0], U[:, 1]), p[:, 2] - np.interp(p[:, 0], U[:, 0], U[:, 2])); b = ((ang / (2 * np.pi) % 1) * 40).astype(int) % 40; side[:, 0] += np.bincount(b, minlength=40); side[:, 1] += np.bincount(b[k], minlength=40)
print(f"{A} on {B}: {tot[0] * a1:.1f} cm2 in sheets; within 8 voxels of anything laid there {tot[1] / tot[0]:.4f}, of followed ground {tot[2] / tot[0]:.4f}; steps of six nodes that jump there {jumps[1] / jumps[0]:.5f}")
print("found on followed ground by angle, fortieths of a turn", " ".join(f"{b / max(a, 1):.2f}" for a, b in side)); rows.sort(key=lambda q: -q[1]); [print(f"  {q[0]} {q[1]:.1f} cm2: laid {q[2]:.3f}, followed {q[3]:.3f}, jumps {q[4]:.4f}") for q in rows[:14]]
