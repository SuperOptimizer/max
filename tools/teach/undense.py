"""undense.py SHEETS MAPS ORDERS.tsv OUT [SHARE (.42)] [MM (5)]: maps for soft3d.py without the places where the nets go dark together over several mm (docs/labels.md, "Dense places"; dense.py's limit from hand-made letters): in the sheet's own order, where the three nets' mean is over .5 on more than SHARE of the papyrus within MM, all maps are 0, unknown. Only for the volume, not for the tests. Prints per sheet cm2 read, cm2 blanked, and the ink that went."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import ndimage as ndi
S, M, F, O = sys.argv[1:5]; SHARE = float((sys.argv + [".42"])[5]) if len(sys.argv) > 5 else .42; R = float(sys.argv[6]) if len(sys.argv) > 6 else 5.; OD = dict(l.split("\t")[:2] for l in open(F).read().split("\n")[1:] if l); UMP = 9.362; Q = 8; A = (UMP * 1e-4) ** 2
def one(k):
    z = np.load(f"{M}/{k}.npz"); r = "r" if OD[k] == "rev" else ""; V = [z[n + r] for n in ("v3", "v4", "st")]; ok = np.all([v > 0 for v in V], 0); i = ok & (np.mean(V, 0, dtype=np.float32) > 1 + 254 * .5); h, w = ok.shape[0] // Q * Q, ok.shape[1] // Q * Q; f = lambda a: a[:h, :w].reshape(h // Q, Q, w // Q, Q).mean((1, 3), dtype=np.float32)
    n = int(R * 1000 / UMP / Q); y, x = np.ogrid[-n:n + 1, -n:n + 1]; D = (y * y + x * x <= n * n).astype(np.float32); from scipy.signal import fftconvolve as fc; a, b = fc(f(ok), D, "same"), fc(f(i), D, "same"); d = (a > .1 * D.sum()) & (b > SHARE * np.maximum(a, 1e-3)); m = np.zeros(ok.shape, bool); m[:h, :w] = np.kron(d, np.ones((Q, Q), bool))
    np.savez_compressed(f"{O}/{k}.npz", **{n: np.where(m, 0, z[n]).astype(np.uint8) for n in z.files}); return k, ok.sum() * A, (ok & m).sum() * A, i.sum() * A, (i & m).sum() * A
if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); T = np.zeros(4)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "8"))) as e:
        for k, *v in e.map(one, [k for k in OD if OD[k] in ("fwd", "rev")]): T += v; print(k, "read %.1f, blanked %.1f; over .5 %.2f, of it gone %.2f cm2" % tuple(v))
    print("ALL read %.1f, blanked %.1f; over .5 %.2f, of it gone %.2f cm2" % tuple(T))
