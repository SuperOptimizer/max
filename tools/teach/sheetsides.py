"""sheetsides.py MAPS OUT.tsv [SHEET ...]: which layer order and handedness the allowed teachers read our sheets in: for each sheet (sheetnets.py's maps) and each of fwd, rev, fwdm, revm the cm2 where the Readers (mean of V3, V4,
m6 over .64), Studio (over .85) and both see ink, patches of .02 mm2 and more, the correlation of the two maps, and the papyrus read."""
import glob, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
A = (9.362e-4) ** 2; D = ("fwd", "rev", "fwdm", "revm")
def big(m): L, n = ndi.label(m, np.ones((3, 3))); b = np.bincount(L.ravel()) * A >= .0002; b[0] = False; return b[L]
def one(s):
    q = [np.load(f"{sys.argv[1]}/{s}/{n}.npz") for n in ("v3", "v4", "m6", "studio")]; o = []
    for d in D:
        a = [z[d] for z in q]; ok = np.all([v > 0 for v in a], 0); r = (a[0].astype(np.float32) + a[1] + a[2]) / 765; t = a[3] / np.float32(255); R, S = big(ok & (r > .64)), big(ok & (t > .85)); k = np.flatnonzero(ok)[::7]
        o.append([ok.sum() * A, R.sum() * A, S.sum() * A, big(R & S).sum() * A, np.corrcoef(r.ravel()[k], t.ravel()[k])[0, 1] if len(k) > 99 else 0.])
    return s, o
if __name__ == "__main__":
    N = sys.argv[3:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(sys.argv[1] + "/*/studio.npz")); T = np.zeros((4, 5))
    with ProcessPoolExecutor(6) as e, open(sys.argv[2], "w", newline="\n") as f:
        f.write("sheet\tpapyrus_cm2" + "".join(f"\t{d}_{k}" for d in D for k in ("readers", "studio", "both", "r")) + "\n")
        for s, o in e.map(one, N): f.write(f"{s}\t{o[0][0]:.2f}" + "".join("\t%.4f\t%.4f\t%.4f\t%.3f" % tuple(v[1:]) for v in o) + "\n"); T += np.array(o) * [1, 1, 1, 1, o[0][0]]
    for d, t in zip(D, T): print(d, "papyrus %.1f cm2; Readers %.3f, Studio %.3f, both %.3f cm2; r %.3f" % (*t[:4], t[4] / max(t[0], 1e-9)))
