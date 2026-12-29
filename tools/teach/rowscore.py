"""rowscore.py SHEETS MAPS OUT.tsv [--tilt DEGREES]: does a sheet show rows of writing, and in which layer order? How much ink a net sees does not tell: the back of a sheet, with its upright fibres, lights up as much as the writing. For each sheet and order the three nets' maps, each less its own blur (1.2 mm) and over
its scatter, are averaged at 56 um a pixel; in windows of 12 x 12 mm (step 6) with 60% papyrus: ROWS = log2 of the variance of the window's row means over that of its column means (writing in lines: above 0; upright fibres: below), kept as the mean over the windows weighted by their papyrus; and
the agreement of Studio with the Readers there, r. OUT: sheet, depth across the stack, cm2, rows and r forward and reverse, windows, and the t value of the difference over windows."""
import glob, os, sys
import numpy as np, tifffile
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
S, M, O = sys.argv[1:4]; TILT = float(sys.argv[sys.argv.index("--tilt") + 1]) if "--tilt" in sys.argv else 0.; K = 6; W = 214
def dn(a): h, w = (n // K * K for n in a.shape); return a[:h, :w].reshape(h // K, K, w // K, K).mean((1, 3))
def nm(m, ok): w = ndi.gaussian_filter(ok.astype(np.float32), 21); b = ndi.gaussian_filter(np.where(ok, m, 0), 21) / np.maximum(w, 1e-3); u = np.where(ok, m - b, 0); return u / max(u[ok].std(), 1e-6)
def one(k):
    q = np.load(f"{M}/{k}.npz"); ok = dn((q["st"] > 0).astype(np.float32)) > .9; R = [k, float((q["st"] > 0).sum() * (9.362e-4) ** 2)]; T = {}
    if ok.sum() < 5000: return R + [np.nan] * 5 + [0, 0.]
    for s in ("", "r"):
        a = nm(dn(q["st" + s].astype(np.float32)), ok); b = nm(dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok); T[s] = ((a + b) / 2, float(np.corrcoef(a[ok], b[ok])[0, 1]))
    if TILT: T = {s: (ndi.rotate(np.where(ok, t, 0), TILT, order=1), r) for s, (t, r) in T.items()}; ok = ndi.rotate(ok.astype(np.float32), TILT, order=1) > .9; T = {s: (np.where(ok, t, 0), r) for s, (t, r) in T.items()}   # lines that do not run along the mesh (tilt.py)
    V = []; H, L = ok.shape
    for y in range(0, max(H - W // 2, 1), W // 2):
        for x in range(0, max(L - W // 2, 1), W // 2):
            z = np.s_[y:y + W, x:x + W]; o = ok[z]; f = o.sum() / W ** 2
            if f < .6: continue
            r = []
            for s in ("", "r"):
                m = np.where(o, T[s][0][z], 0); v = [];
                for ax in (1, 0): n = o.sum(ax); g = n > W * .4; p = m.sum(ax)[g] / n[g]; v.append(np.var(p))
                r.append(np.log2(max(v[0], 1e-6) / max(v[1], 1e-6)))
            V.append((f, *r))
    if not V: return R + [np.nan, np.nan, T[""][1], T["r"][1], np.nan, 0, 0.]
    V = np.array(V); d = V[:, 2] - V[:, 1]; n = len(V); m = np.average(V[:, 1:], axis=0, weights=V[:, 0]); return R + [m[0], m[1], T[""][1], T["r"][1], float((V[:, 2] > 0).mean()), n, float(d.mean() / max(d.std() / max(n / 3, 1) ** .5, .05)) if n > 2 else 0.]
if __name__ == "__main__":
    F = sorted(os.path.basename(f)[:-4] for f in glob.glob(M + "/*.npz") if ".tmp" not in f)
    C, D = {}, {}
    for k in F:
        a = np.stack([tifffile.imread(f"{S}/{k}/{c}.tif")[::8, ::8] for c in "zyx"], -1).astype(float); p = a[(a >= 0).all(-1)]
        if not len(p): continue
        q, i = np.unique((p[:, [0, 2]] // 256).astype(int), axis=0, return_inverse=True); i = i.ravel(); n = np.bincount(i); m = np.bincount(i, p[:, 1]) / n
        for u, y, c in zip(map(tuple, q), m, n): C.setdefault(u, []).append((y, k, c))
    for L in C.values():
        y = np.array([l[0] for l in L])
        for l in L: D.setdefault(l[1], []).append(((l[0] - y.min()) / max(y.max() - y.min(), 1), l[2]))
    with ProcessPoolExecutor(12) as e: R = list(e.map(one, F))
    dp = {k: np.average([v[0] for v in d], weights=[v[1] for v in d]) for k, d in D.items()}; R.sort(key=lambda r: dp.get(r[0], 9)); N = "sheet depth cm2 rows_fwd rows_rev r_fwd r_rev share_rev_over_0 windows t".split()
    open(O, "w", newline="\n").write("\t".join(N) + "\n" + "".join("\t".join([r[0], "%.3f" % dp.get(r[0], np.nan), *("%.3f" % v for v in r[1:])]) + "\n" for r in R))
    for r in R: print(r[0], "depth %.2f" % dp.get(r[0], np.nan), "%5.1f cm2 rows fwd %5.2f rev %5.2f | r %.2f %.2f | windows over 0 in rev %.2f of %d, t %.1f" % tuple(r[1:]))
