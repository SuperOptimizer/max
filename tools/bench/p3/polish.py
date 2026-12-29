"""polish.py UW J IN.n OUT.n K ..: the full solve (uw solve, every patch by itself) over all slabs at once, started from units.py's answer. Prints what is asked for in vain before and after, and the time"""
import sys, os, time, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); AV, sys.argv = sys.argv, sys.argv[:1]
import joinslabs as J
UW, D, I, O = AV[1:5]; ks = sorted(map(int, AV[5:])); E, S, at, ne = J.joined(D, ks); c = np.fromfile(I, "i4"); w = E["w"].astype("f8")
def miss(c): r = w * abs(c[E["b"]] - c[E["a"]] - E["k"]); return f"links {r[:ne].sum() / w[:ne].sum():.5f}, shared {r[ne:].sum() / max(w[ne:].sum(), 1):.5f}, all {r.sum() / 1e6:.2f} M"
J.say(f"{len(c)} patches, {len(E)} links; before: {miss(c)}"); t = time.time()
with open(O + ".g", "wb") as f: f.write(b"uwv1 %d %d\n" % (len(c), len(E))); f.write(c.astype("i4").tobytes()); f.write(E.tobytes())
S.astype("i4").tofile(O + ".s"); J.say(J.run(UW, O + ".g", O + ".tmp", O + ".s")); os.replace(O + ".tmp", O); [os.remove(O + e) for e in (".g", ".s")]; c2 = np.fromfile(O, "i4"); d = c2 - c; v, n = np.unique(d, return_counts=True); J.say(f"after {time.time() - t:.0f} s: {miss(c2)}; patches moved {1 - n.max() / len(d):.4f}")
