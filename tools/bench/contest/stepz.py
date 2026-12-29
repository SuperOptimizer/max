"""stepz.py M SLABS.txt [GRADE 3]: fibstep.py's steps (M-steps.npz, M.xyz.f4, M.txt) of one grade by slab of the scroll: share landing on another sheet, its error, how many steps; slabs with under 300 steps are put to the next ones"""
import sys, os, numpy as np
O, SL = sys.argv[1:3]; GRD = int(sys.argv[3]) if len(sys.argv) > 3 else 3; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../p3/fibstep.py")).read(); a, b = src.index("GR = np.arange"), src.index("def moved"); from scipy.ndimage import gaussian_filter1d as g1
Z = np.load(O + "-steps.npz"); R = Z["R"].astype("f8"); TAU = Z["noise"].astype("f8"); exec(src[a:b]); h, w = (int(v) for v in open(O + ".txt").read().split()[:2]); X = np.memmap(O + ".xyz.f4", "f4", "r", shape=(h, w, 3)); R = R[R[:, 3] == GRD]
z = np.array([X[int(24 + i * 48), int(24 + j * 48), 0] for i, j in R[:, 1:3]]) * 2 - .5; S = np.array([[int(v) for v in l.split()[:2]] for l in open(SL)]); k = S[np.abs(z[:, None] - (S[:, 1] + 372)[None]).argmin(1), 0]; e, s, _ = share(R); print(f"all {len(R)} steps: {e:.3f} +- {s:.3f}"); on = []
for q in sorted(set(k)):
    on.append(q); m = np.isin(k, on)
    if m.sum() < 300 and q != max(k): continue
    if m.sum() > 60: e, s, _ = share(R[m]); lo = min(S[S[:, 0] == v, 1][0] for v in on); print(f"slab {on[0]}{'' if len(on) == 1 else ' to ' + str(on[-1])}, z {lo:,}: {e:.3f} +- {s:.3f} of {m.sum()}")
    on = []
