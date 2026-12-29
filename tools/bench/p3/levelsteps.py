"""levelsteps.py MAP UMB OUT.tsv: does the strip step in height where one part ends and the next begins? Along each row of the map (every .6 mm) from the last papyrus followed (grade 2, 3) before a gap or bridge to the first after it, GAP (20) mm at most: the change of its real height z. A place: neighbouring rows with a step over STEP (3) mm the same way, at least 3 rows (1.8 mm). Control: the same change over the same distance where papyrus is followed without a break. OUT.tsv: height of the place, step (mm), its rows, gap, turn, column and row, z y x (cells of 18.7 um), papyrus followed within 1 cm on either side in those rows (cm2)"""
import sys, os, numpy as np
AV = list(sys.argv); sys.argv = ["x", "x"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import flat as F
from scipy.ndimage import label
S = F.Strip(AV[1], AV[2]); ST = F.ST; px = ST * .0749; GAP, STEP = float(os.environ.get("GAP", 20)), float(os.environ.get("STEP", 3)); G = np.array(S.G[ST // 2::ST, ST // 2::ST]); k = (G >= 2) & S.g; z = S.P[..., 0] * .018724; n = int(GAP / px); A, C = [], []; rng = np.random.default_rng(0)
for v in range(len(k)):
    u = np.nonzero(k[v])[0]; a, b = u[:-1], u[1:]; g = (b - a > 1) & (b - a <= n); a, b = a[g], b[g]; A.append(np.c_[np.full(len(a), v), a, b, z[v, b] - z[v, a]])
    run = np.r_[0, np.cumsum(~k[v])]; d = (b - a)[rng.integers(0, max(len(a), 1), 400)] if len(a) else np.zeros(0, int); c = rng.integers(0, k.shape[1] - n - 1, len(d)); y = (run[c + d + 1] - run[c]) == 0; C.append((z[v, c + d] - z[v, c])[y])
A = np.concatenate(A); C = np.concatenate(C); d = A[:, 3]; print(f"{len(A)} crossings of a gap or bridge: |step| median {np.median(abs(d)):.2f} mm, 90 % {np.quantile(abs(d), .9):.2f}, 99 % {np.quantile(abs(d), .99):.2f}; over {STEP:.0f} mm {np.mean(abs(d) > STEP):.4f} | without a break, the same distances ({len(C)}): {np.median(abs(C)):.2f}, {np.quantile(abs(C), .9):.2f}, {np.quantile(abs(C), .99):.2f}; {np.mean(abs(C) > STEP):.4f}"); L = []
for sg in (1, -1):
    y = A[d * sg > STEP].astype("f8"); M = np.zeros((len(k) + 2, k.shape[1]), bool)
    for v, a, b, _ in y: M[int(v) + 1, int(a):int(b) + 1] = True
    B, m = label(M); w = B[y[:, 0].astype(int) + 1, y[:, 1].astype(int)]
    for i in range(1, m + 1):
        q = y[w == i]
        if len(np.unique(q[:, 0])) < 3: continue
        v, a, b = (int(np.median(q[:, c])) for c in (0, 1, 2)); r = np.unique(q[:, 0]).astype(int); e = int(10 / px); a0, b0 = int(q[:, 1].min()), int(q[:, 2].max()); near = k[r, max(a0 - e, 0):b0 + e + 1].sum() * (px / 10) ** 2; L.append((np.median(q[:, 3]), len(r) * px, (b - a) * px, S.T[v, a], a * ST, v * ST, *S.P[v, a], near))
L.sort(key=lambda t: -abs(t[0]) * t[1]); open(AV[3], "w").write("step mm\theight mm\tgap mm\tturn\tcolumn\trow\tz\ty\tx\tcm2 beside\n" + "\n".join("%.1f\t%.1f\t%.1f\t%.2f\t%d\t%d\t%.0f\t%.0f\t%.0f\t%.2f" % t for t in L) + "\n"); s = np.array([t[0] for t in L]) if L else np.zeros(1); h = np.array([t[1] for t in L]) if L else np.zeros(1)
print(f"places over {STEP:.0f} mm: {len(L)}, {sum(t[-1] for t in L):.0f} cm2 beside them; over 5 mm {int((abs(s) > 5).sum())}, over 10 mm {int((abs(s) > 10).sum())}; 1 cm high and more {int((h >= 10).sum())}"); [print("  %.1f mm over %.1f mm of height, gap %.1f mm, turn %.1f, column %d row %d, z y x %.0f %.0f %.0f, %.1f cm2" % t) for t in L[:14]]
T = np.array([t[3] for t in L]); print("by turns of 20:", np.histogram(T, np.arange(0, 181, 20))[0].tolist())
