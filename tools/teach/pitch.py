"""pitch.py MAPS LINES.tsv ANGLE: is there one line spacing? The second half of the rule for "a fragment shows writing" (the first: lines.py). First used on cass94snumero and PHerc1592p after lines.py's results were seen, there with no numbers fixed; the numbers below were fixed on 2026-12-25 knowing those
two fragments, and before the full PHerc1756p and the evenly spread samples of PHerc1585p, 0525 and 1482p were read (3 or 4 earlier sheets of each had been looked at with looser measures).
  Curve: for every sheet of LINES.tsv, on its better side (the written one, if lines.py is right) and on the other, the autocorrelation of the row means in windows 24 mm tall and 12 wide (step 6, 80% papyrus; the maps not blurred, turned by lines.py's ANGLE), averaged over its windows; sheets with fewer than
  3 windows are left out; then the mean over the sheets. TOP: the highest value of that mean curve between 3.5 and 8 mm; its lag is the spacing. Any spacing will do.
  Chance: the same with the windows' upright strips, 3 mm wide, shifted up or down at random, 200 draws, each with its own top.
  ONE SPACING if (1) the better side's top is over the top of every chance draw; (2) it is .08 or more over the other side's top; (3) at least half of the sheets have their own highest value between 3 and 8 mm within .6 mm of the fragment's spacing (evenly spread they would be a quarter).
  CANNOT BE JUDGED with fewer than 6 such sheets: neither passed nor failed. A fragment shows writing when lines.py and this both say so."""
import os, sys
LT, AN = sys.argv[2], float(sys.argv[3]); sys.argv = ["x", "-", sys.argv[1], "-"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, rowscore as rs
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
L = [l.split("\t") for l in open(LT).read().split("\n")[1:] if l]; H, W, P, NS, ND = 428, 214, 178, 4, 200; w = W // NS
def ac(v):  # rows along the last axis
    v = v - v.mean(-1, keepdims=True); d = np.maximum((v * v).mean(-1), 1e-12); return np.stack([(v[..., :H - g] * v[..., g:]).mean(-1) / d for g in range(P)], -1)
def one(l):
    q = np.load(f"{rs.M}/{l[0]}.npz"); ok = rs.dn((q["st"] > 0).astype(np.float32)) > .9; b = float(l[4]) >= float(l[5]); K = ndi.rotate(ok.astype(np.float32), AN, order=1) > .9; R = []; C = []; rng = np.random.default_rng(int(l[0][1:]) + 7)
    for j, s in enumerate(("", "r") if b else ("r", "")):
        t = (rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2; u = np.where(K, ndi.rotate(np.where(ok, t, 0), AN, order=1), 0); r = []
        for y in range(0, max(K.shape[0] - H + 1, 1), 107):
            for x in range(0, max(K.shape[1] - W + 1, 1), 107):
                m = K[y:y + H, x:x + W]
                if m.shape != (H, W) or m.mean() < .8: continue
                e = u[y:y + H, x:x + W]; r.append(ac(e.sum(1) / np.maximum(m.sum(1), 20)))
                if j: continue
                s0 = e[:, :NS * w].reshape(H, NS, w).sum(2); n0 = m[:, :NS * w].reshape(H, NS, w).sum(2); i = (np.arange(H)[None, :, None] + rng.integers(0, H, (ND, 1, NS))) % H; k = np.arange(NS); C.append(ac(s0[i, k].sum(2) / np.maximum(n0[i, k].sum(2), 20)))
        R.append(np.mean(r, 0) if len(r) >= 3 else None)
    return l[0], R, np.mean(C, 0) if len(C) >= 3 else None
if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "10"))) as e: R = [r for r in e.map(one, L) if r[1][0] is not None]
    mm = np.arange(P) * .056; print(len(R), "of", len(L), "sheets have 3 windows or more")
    if len(R) < 6: print("CANNOT BE JUDGED"); raise SystemExit
    g = [int(v / .056) for v in np.arange(1, 10, .5)]; a, b = int(np.ceil(3.5 / .056)), int(8 / .056) + 1; X = [np.stack([r[1][j] for r in R]) for j in (0, 1)]; C = np.stack([r[2] for r in R]).mean(0)
    print("lag mm      ", " ".join("%5.1f" % mm[i] for i in g))
    for n, x in zip(("better side", "other side "), X): print(n, " ".join("%5.2f" % v for v in x.mean(0)[g]))
    m = X[0].mean(0); k = int(m[a:b].argmax()) + a; o = X[1].mean(0)[a:b].max(); c = C[:, a:b].max(1); a3 = int(3 / .056); own = mm[X[0][:, a3:b].argmax(1) + a3]; sh = float(np.mean(np.abs(own - mm[k]) <= .6)); ok = m[k] > c.max() and m[k] - o >= .08 and sh >= .5
    print("spacing %.1f mm: top %.3f; other side's top %.3f; chance: mean %.3f, most %.3f; sheets within .6 mm of it %.2f" % (mm[k], m[k], o, c.mean(), c.max(), sh)); print("ONE SPACING" if ok else "NOT one spacing")
