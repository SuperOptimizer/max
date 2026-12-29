"""strips.py BANK ARM=FOLDER ..      drawn ink on our own unwraps, as they are read in earnest: BANK of `LAB=.. cut.py` (its .hand: 1 the written face's blank, 2 ink), a map a net (FOLDER/NAME.map of `flat2d read`), and v3, v4, st and their mean as published. The same pixels for all, each once (a piece's middle part); AUC, the blank marked where half of the ink is found, and the errors of the differences to the first arm by drawing the pieces again.
RIM=1: also apart, the pixels within 128 of a piece's rim, where a piece read alone lacks surroundings, and the others"""
import os, subprocess, sys
import numpy as np
F2 = os.path.dirname(os.path.abspath(__file__)) + "/../../out/flat2d" + (".exe" if os.name == "nt" else "")
def auc(p, b): return float((p * (np.cumsum(b) - b / 2)).sum() / max(p.sum() * b.sum(), 1))
def main():
    b, arms = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]; h = np.fromfile(b + ".idx", "<i8")[:6]; P, n = int(h[1]), int(h[3]); u = os.path.basename(b); l = np.fromfile(b + ".hand", "u1").reshape(n, P, P); raw = np.frombuffer(subprocess.run([F2, "show", b], stdout=subprocess.PIPE, check=True).stdout, "u1").reshape(n, 4, P, P)
    M = {k: np.fromfile(f"{d}/{u}.map", "u1").reshape(n, -1, P, P).astype("f4").mean(1) for k, d in arms}; pub = os.environ.get("PUBLIC", "1") == "1"
    if pub: M |= {k: raw[:, i].astype("f4") for i, k in ((1, "v3"), (2, "v4"), (3, "st"))}; M["mean"] = raw[:, 1:].astype("f4").mean(1)
    ok = np.all([m > 0 for m in M.values()], 0) & (l > 0); c = np.zeros((P, P), bool); c[25:-24, 25:-24] = True; ok &= c; e = np.minimum(np.arange(P), np.arange(P)[::-1]); rim = np.minimum(e[:, None], e[None]) < 128; use = np.nonzero((ok).any((1, 2)))[0]; g = np.random.default_rng(1).multinomial(len(use), np.full(len(use), 1 / len(use)), 400).astype(float)
    for t, q in [("all", ok)] + ([("near a piece's rim", ok & rim), ("in its middle", ok & ~rim)] if os.environ.get("RIM") == "1" else []):
        print(f"\n{u}, {t}: {len(use)} pieces, {(q & (l == 2)).sum() * 87.65e-8:.2f} cm2 of ink, {(q & (l == 1)).sum() * 87.65e-8:.2f} of blank"); R = {}
        for k, m in M.items():
            H = np.stack([[np.histogram(m[i][q[i] & (l[i] == v)], 1020, (0, 255))[0] for v in (2, 1)] for i in use]).astype(float); p, w = H.sum(0); Q = np.einsum("tc,cvx->tvx", g, H); cu = np.cumsum(p[::-1]); f = np.cumsum(w[::-1])[np.searchsorted(cu, cu[-1] / 2)] / max(w.sum(), 1); R[k] = auc(p, w), f, np.array([auc(*x) for x in Q])
        z = next(iter(R))
        for k, (a, f, x) in R.items(): print(f"  {k:12s} AUC {a:.4f}   blank marked {100 * f:5.1f} %   less {z} {a - R[z][0]:+.4f} +- {np.std(x - R[z][2]):.4f}")
main()
