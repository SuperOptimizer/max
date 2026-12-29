"""tilt.py MAPS [ANGLES, -40:41:8 [LOW]]: rowscore.py's ROWS with the maps turned by each angle first (degrees), forward and reverse; LOW: first blurred by that many mm (.8 keeps lines about 5 mm apart, as on cass94snumero, and takes the fibres out): a fragment whose lines do not run along the mesh's rows would show here. Prints for every angle the mean over the sheets (weighted by windows) and how many sheets are over .2, then each sheet's best angle in either order."""
import glob, os, sys
sys.argv = [sys.argv[0], "-", sys.argv[1], "-"] + sys.argv[2:]
import numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rowscore as rs
A = list(range(*map(int, (sys.argv[4] if len(sys.argv) > 4 else "-40:41:8").split(":")))); W = rs.W; LOW = float(sys.argv[5]) / .056 if len(sys.argv) > 5 else 0
def one(k):
    q = np.load(f"{rs.M}/{k}.npz"); ok = rs.dn((q["st"] > 0).astype(np.float32)) > .9; o = np.full((2, len(A)), np.nan); c = np.zeros(len(A))
    if ok.sum() < 5000: return k, o, c
    T = [(rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2 for s in ("", "r")]
    if LOW: T = [ndi.gaussian_filter(np.where(ok, t, 0), LOW) / np.maximum(ndi.gaussian_filter(ok.astype(np.float32), LOW), .3) for t in T]
    for i, a in enumerate(A):
        K = ndi.rotate(ok.astype(np.float32), a, order=1) > .9; U = [np.where(K, ndi.rotate(np.where(ok, t, 0), a, order=1), 0) for t in T]; H, L = K.shape; r = []
        for y in range(0, max(H - W // 2, 1), W // 2):
            for x in range(0, max(L - W // 2, 1), W // 2):
                z = np.s_[y:y + W, x:x + W]; m = K[z]
                if m.sum() < .6 * W * W: continue
                v = []
                for u in U:
                    e = []
                    for ax in (1, 0): n = m.sum(ax); g = n > W * .4; e.append(np.var(u[z].sum(ax)[g] / n[g]))
                    v.append(np.log2(max(e[0], 1e-6) / max(e[1], 1e-6)))
                r.append(v)
        if r: o[:, i] = np.mean(r, 0); c[i] = len(r)
    return k, o, c
if __name__ == "__main__":
    F = sorted(os.path.basename(f)[:-4] for f in glob.glob(rs.M + "/*.npz") if ".tmp" not in f)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "10"))) as e: R = [r for r in e.map(one, F) if r[2].max() >= 4]
    O = np.stack([r[1] for r in R]); C = np.stack([r[2] for r in R]); print(len(R), "sheets; angle, fwd, rev, sheets over .2 fwd, rev")
    for i, a in enumerate(A): w = C[:, i]; g = w > 0; print("%4d  %6.3f %6.3f  %3d %3d" % (a, *(np.average(O[g, s, i], weights=w[g]) for s in (0, 1)), *((O[g, s, i] > .2).sum() for s in (0, 1))))
    for r in R: b = [int(np.nanargmax(r[1][s])) for s in (0, 1)]; print(r[0], "windows %d best fwd %.2f at %d, rev %.2f at %d" % (r[2].max(), r[1][0][b[0]], A[b[0]], r[1][1][b[1]], A[b[1]]))
