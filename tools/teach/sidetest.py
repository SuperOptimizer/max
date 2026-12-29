"""sidetest.py SHEETS MAPS OUT.tsv MARGIN [--second SEEN.txt] | sidetest.py --margin MAPS:fwd|rev ... : which sheets of a fragment may carry labels, and on which side. The rule (2026-12-25; the numbers fixed here before any half was scored; whole-sheet shares of 14 sheets of PHerc1585p, 28 of 1756p and 69 of cass94snumero had been seen):
  Halves. The sheet turned by the fragment's angle is cut from top to bottom, across the lines, where half its papyrus lies on either side, 3 mm left out between. The half with more 12 mm windows (the left if equal) is for the ROWS, the other for the AMOUNT. (Cut along the lines, half a sheet is lower than the spacing test's 24 mm.
  So a line of writing does run into both halves; what the halves share under chance is the kind of papyrus on that side, and no cut removes that.)
  (1) lines: lines.py's score, chance and thresholds on the rows' half, the angle chosen there too; 4 windows or more. It names the side.
  (2) spacing: pitch.py's curve on the rows' half; the fragment's spacing is the top of the mean over sheets; the sheet's own highest value between 3 and 8 mm lies within .6 mm of it; 2 windows or more. The fragment must have one spacing: over every chance draw.
  (3) amount: on the other half, 2 cm2 or more, a = share of the three nets' mean over .5 on that side, b on the other: log2((a + .005) / (b + .005)) is MARGIN or more.
  A sheet too small for any of the three is unknown. Passing: all three. Then lineorders.py: beside a passing sheet on both sides.
  By chance: (a) 200 draws with the rows' half cut into upright strips 3 mm wide, each shifted up or down at random, (1) and (2) scored on them, (3) as measured; (b) sides swapped: sheets that pass (1) and (2) and whose amount says the other side by the same margin.
  --second: the changed rule for PHerc1585p (2026-12-25, written before the unread sheets were read). Why: under the rule above it failed, 1 of the 34 sheets read passing and 1 with the sides swapped, because half a sheet seldom holds two windows of 24 x 12 mm (8 of 34); that was seen after looking.
  So the spacing is judged for the fragment, not the half sheet: pitch.py's curve on whole sheets (3 windows or more), over the sheets with lines on their rows' half, 6 or more, on the side those name; its top must be over the other side's and over every chance draw's. (1) and (3) stay, sheet by sheet, on separate halves.
  A sheet with lines AGREES if the amount on its other half says the same side by MARGIN, DISAGREES if it says the other by MARGIN, else it is undecided. The fragment passes if, among the sheets NOT in SEEN.txt alone (angle and spacing from those too), 10 or more agree, at least 3 times as many as disagree, the two-sided
  sign test on agree against disagree is under .01, and there is one spacing. Reading stops early only if, with half of the unread sheets read, fewer agree than disagree. If it passes: agreeing sheets (the seen ones on the same terms) and those between two such; if it fails the fragment is closed, no third rule.
  --margin: sheets whose written side is known: tiles of 20 x 20 mm, 70% papyrus, the same log2 ratio, written side over back. MARGIN = the smallest value, not under log2(1.5), that at most 5% of tiles reach for the WRONG side (mean of the scrolls' shares). Printed with the share that reaches it for the right one."""
import glob, os, sys
import numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
AR = sys.argv[1:]; CAL = AR[0] == "--margin"; sys.argv = ["x", "-", "-" if CAL else AR[1], "-"]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rowscore as rs
A = list(range(-40, 41, 10)); W, NS, ND = rs.W, 4, 200; w = W // NS; LOW = .8 / .056; GAP = 27; H2, P = 428, 178; J = int(os.environ.get("JOBS", "10")); PX = .0056 ** 2; E = .005
def share(q, s): return rs.dn((np.mean([q[n + s] for n in ("v3", "v4", "st")], 0, dtype=np.float32) > 128).astype(np.float32))   # u8 1 + 254 p
def load(f):
    q = np.load(f); q = {k: q[k] for k in ("v3", "v4", "st", "v3r", "v4r", "str")}; ok = rs.dn((q["st"] > 0).astype(np.float32)) > .9; return q, ok
def halves(K, o):  # columns of the two halves in the turned frame
    c = np.cumsum(K.sum(0)); m = int(np.searchsorted(c, c[-1] / 2)); x = np.flatnonzero(K.any(0)); return (x[0], max(m - GAP, x[0])), (min(m + GAP, x[-1]), x[-1] + 1)
def windows(K, h, w0, step, need):
    y = np.flatnonzero(K.any(1)); return [(a, b) for a in range(y[0], max(y[-1] - h // 2, y[0] + 1), step) for b in range(0, max(K.shape[1] - w0 // 2, 1), step) if K[a:a + h, b:b + w0].sum() >= need * h * w0]
def rows(K, U, rng):
    r, c = [], []; f = lambda s, n: np.where(n > W * .4, s / np.maximum(n, 1), np.nan)
    for y, x in windows(K, W, W, W // 2, .6):
        m = np.zeros((W, W), np.float32); e = K[y:y + W, x:x + W]; m[:e.shape[0], :e.shape[1]] = e; n0 = m[:, :NS * w].reshape(W, NS, w).sum(2); g = m.sum(0); gc = g > W * .4; ix = (np.arange(W)[None, :, None] + rng.integers(0, W, (ND, 1, NS))) % W; nd = n0[ix, np.arange(NS)].sum(2); v, z = [], []
        for u in U:
            p = np.zeros((W, W), np.float32); p[:e.shape[0], :e.shape[1]] = u[y:y + W, x:x + W]; col = max(np.var(p.sum(0)[gc] / g[gc]), 1e-6); s0 = p[:, :NS * w].reshape(W, NS, w).sum(2); v.append(np.log2(max(np.nanvar(f(s0.sum(1), n0.sum(1))), 1e-6) / col)); z.append(np.log2(np.maximum(np.nanvar(f(s0[ix, np.arange(NS)].sum(2), nd), axis=1), 1e-6) / col))
        r.append(v); c.append(z)
    return (len(r), np.mean(r, 0), np.mean(c, 0)) if r else (0, np.full(2, np.nan), np.full((2, ND), np.nan))
def turn(q, ok, a):
    K = ndi.rotate(ok.astype(np.float32), a, order=1) > .9; return K, lambda t: np.where(K, ndi.rotate(np.where(ok, t, 0), a, order=1), 0)
def pick(K):  # rows' half, amount's half
    h = halves(K, 0); n = [len(windows(K[:, a:b], W, W, W // 2, .6)) if b > a and K[:, a:b].any() else 0 for a, b in h]; return h if n[0] >= n[1] else h[::-1]
def one(f):
    q, ok = load(f); k = os.path.basename(f)[:-4]; N = np.zeros(len(A), int); R = np.full((len(A), 2), np.nan); C = np.full((len(A), 2, ND), np.nan); rng = np.random.default_rng(int(k[1:]) + 11)
    if ok.sum() < 5000: return k, ok.sum() * PX, N, R, C
    B = np.maximum(ndi.gaussian_filter(ok.astype(np.float32), LOW), .3); T = [ndi.gaussian_filter(np.where(ok, (rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2, 0), LOW) / B for s in ("", "r")]
    for i, a in enumerate(A):
        K, t = turn(q, ok, a); a0, a1 = pick(K)[0]
        if a1 > a0 and K[:, a0:a1].any(): N[i], R[i], C[i] = rows(K[:, a0:a1], [t(u)[:, a0:a1] for u in T], rng)
    return k, ok.sum() * PX, N, R, C
def ac(v):
    v = v - v.mean(-1, keepdims=True); d = np.maximum((v * v).mean(-1), 1e-12); return np.stack([(v[..., :H2 - g] * v[..., g:]).mean(-1) / d for g in range(P)], -1)
def two(a):  # spacing curves of the rows' half, both sides, with chance; the amount's half: cm2, shares
    f, an = a; q, ok = load(f); K, t = turn(q, ok, an); h, g = pick(K); S = []; C = []; rng = np.random.default_rng(int(os.path.basename(f)[1:-4]) + 13); m = K[:, h[0]:h[1]]; L = windows(m, H2, W, 107, .8) if m.any() else []; L = [l for l in L if m[l[0]:l[0] + H2, l[1]:l[1] + W].shape == (H2, W)]
    for s in ("", "r"):
        u = t((rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2)[:, h[0]:h[1]]; r, c = [], []
        for y, x in L:
            e, n = u[y:y + H2, x:x + W], m[y:y + H2, x:x + W]; r.append(ac(e.sum(1) / np.maximum(n.sum(1), 20))); s0 = e[:, :NS * w].reshape(H2, NS, w).sum(2); n0 = n[:, :NS * w].reshape(H2, NS, w).sum(2); i = (np.arange(H2)[None, :, None] + rng.integers(0, H2, (ND, 1, NS))) % H2; c.append(ac(s0[i, np.arange(NS)].sum(2) / np.maximum(n0[i, np.arange(NS)].sum(2), 20)))
        S.append(np.mean(r, 0) if r else None); C.append(np.mean(c, 0) if c else None)
    z = K[:, g[0]:g[1]]; return len(L), S, C, z.sum() * PX, [float(t(share(q, s))[:, g[0]:g[1]][z].mean()) if z.any() else np.nan for s in ("", "r")]
def tiles(a):
    f, sd = a; q, ok = load(f); X = [share(q, s) for s in ("", "r")]; n = 357; r = []
    for y in range(0, ok.shape[0] - n + 1, n):
        for x in range(0, ok.shape[1] - n + 1, n):
            m = ok[y:y + n, x:x + n]
            if m.mean() >= .7: v = [u[y:y + n, x:x + n][m].mean() for u in X]; r.append(v if sd == "fwd" else v[::-1])
    return r
lr = lambda a, b: np.log2((a + E) / (b + E))
def margin():
    D = []
    with ProcessPoolExecutor(J) as e:
        for a in AR[1:]:
            d, s = a.rsplit(":", 1); X = np.array([v for r in e.map(tiles, [(f, s) for f in sorted(glob.glob(d + "/*.npz")) if ".tmp" not in f]) for v in r]); l = lr(X[:, 0], X[:, 1]); D.append(l); print(os.path.basename(d), "written side", s, len(l), "tiles; share over .5: written %.4f, back %.4f; log2 ratio 5/25/50/75/95%%: %s; right side %.2f of tiles" % (*X.mean(0), np.percentile(l, (5, 25, 50, 75, 95)).round(2), (l > 0).mean()))
    m = next(v for v in np.arange(np.log2(1.5), 12, .01) if np.mean([(l <= -v).mean() for l in D]) <= .05); print("MARGIN %.2f (a factor of %.1f): wrong side reaches it on %s of the scrolls' tiles, the right side on %s" % (m, 2 ** m, [round(float((l <= -m).mean()), 3) for l in D], [round(float((l >= m).mean()), 3) for l in D]))
def whole(a):
    f, an, b = a; q, ok = load(f); K, t = turn(q, ok, an); R = []; C = None; rng = np.random.default_rng(int(os.path.basename(f)[1:-4]) + 17); L = [l for l in windows(K, H2, W, 107, .8) if K[l[0]:l[0] + H2, l[1]:l[1] + W].shape == (H2, W)]
    if len(L) < 3: return None
    for j, s in enumerate(("", "r") if b == 0 else ("r", "")):
        u = t((rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2); r, c = [], []
        for y, x in L:
            e, n = u[y:y + H2, x:x + W], K[y:y + H2, x:x + W]; r.append(ac(e.sum(1) / np.maximum(n.sum(1), 20)))
            if j == 0: s0 = e[:, :NS * w].reshape(H2, NS, w).sum(2); n0 = n[:, :NS * w].reshape(H2, NS, w).sum(2); i = (np.arange(H2)[None, :, None] + rng.integers(0, H2, (ND, 1, NS))) % H2; c.append(ac(s0[i, np.arange(NS)].sum(2) / np.maximum(n0[i, np.arange(NS)].sum(2), 20)))
        R.append(np.mean(r, 0)); C = np.mean(c, 0) if j == 0 else C
    return R[0], R[1], C
def second():
    from scipy.stats import binomtest
    MP, O, MG = AR[1], AR[2], float(AR[3]); seen = set(open(AR[5]).read().split()); F = sorted(f for f in glob.glob(MP + "/*.npz") if ".tmp" not in f)
    with ProcessPoolExecutor(J) as e: R = [r + (f,) for r, f in zip(e.map(one, F), F)]
    Q = [r for r in R if r[2].min() >= 4]; new = np.array([r[0] not in seen for r in Q]); X = np.stack([r[3] for r in Q]); C = np.stack([r[4] for r in Q]); M = np.nanmean(C, 3)
    def judge(x): i = int(np.argmax(np.mean((x - M).max(2)[new], 0))); t = np.percentile(C[:, i].max(1), 99, axis=1); b = x[:, i].argmax(1); return i, t, b, (x[:, i].max(1) > t) & (np.abs(x[:, i, 0] - x[:, i, 1]) >= .5)
    i, t, b, h = judge(X)
    with ProcessPoolExecutor(J) as e: Y = list(e.map(two, [(r[5], A[i]) for r in Q])); jj = [j for j in range(len(Q)) if h[j] and new[j]]; Z = [z for z in e.map(whole, [(Q[j][5], A[i], b[j]) for j in jj]) if z is not None]
    big = np.array([y[3] >= 2 for y in Y]); L = np.array([lr(*y[4]) if g else np.nan for y, g in zip(Y, big)]); am = lambda side: big & (np.where(side == 0, L, -L) >= MG)
    print("%d sheets read, %d not seen before; judged (4 windows in the rows' half) %d, new %d; angle %d" % (len(R), sum(r[0] not in seen for r in R), len(Q), new.sum(), A[i]))
    for n, m in (("NEW", new), ("seen before", ~new)): print(n, "with lines %d (forward %d, reverse %d); the other half agrees %d, undecided or small %d, disagrees %d" % ((h & m).sum(), (h & m & (b == 0)).sum(), (h & m & (b == 1)).sum(), (h & m & am(b)).sum(), (h & m & ~am(b) & ~am(1 - b)).sum(), (h & m & am(1 - b)).sum()))
    D = []
    for d in range(ND): _, _, bd, hd = judge(C[..., d]); D.append((int((hd & new & am(bd)).sum()), int((hd & new & am(1 - bd)).sum())))
    D = np.array(D); y, n = int((h & new & am(b)).sum()), int((h & new & am(1 - b)).sum()); p = binomtest(y, y + n).pvalue if y + n else 1.; one_sp = False; print("shifted strips: agree %.2f on average, most %d; disagree %.2f, most %d" % (D[:, 0].mean(), D[:, 0].max(), D[:, 1].mean(), D[:, 1].max()))
    if len(Z) >= 6: a, z = int(np.ceil(3.5 / .056)), int(8 / .056) + 1; c = np.mean([v[0] for v in Z], 0); o = np.mean([v[1] for v in Z], 0)[a:z].max(); ch = np.mean([v[2] for v in Z], 0)[:, a:z].max(1).max(); k = int(c[a:z].argmax()) + a; one_sp = c[k] > o and c[k] > ch; print("spacing on %d new sheets with lines: %.1f mm, top %.3f, other side %.3f, most by chance %.3f" % (len(Z), k * .056, c[k], o, ch))
    else: print("spacing: only %d sheets large enough" % len(Z))
    print("agree %d, disagree %d, sign test p = %.4f:" % (y, n, p), "PASSES" if y >= 10 and y >= 3 * n and p < .01 and one_sp else "does NOT pass")
    open(O, "w", newline="\n").write("sheet\ty\tcm2\twindows\tfwd\trev\tchance99\tside\tlines\tnew\tverdict\tshare_fwd\tshare_rev\tlog2\n" + "".join("%s\t0\t%.2f\t%d\t%.3f\t%.3f\t%.3f\t%s\t%s\t%d\t%s\t%.4f\t%.4f\t%.2f\n" % (Q[j][0], Q[j][1], Q[j][2][i], *X[j, i], t[j], ("fwd", "rev")[b[j]] if h[j] and am(b)[j] else "none", ("fwd", "rev")[b[j]] if h[j] else "none", new[j], "-" if not h[j] else "agrees" if am(b)[j] else "disagrees" if am(1 - b)[j] else "undecided", *Y[j][4], L[j]) for j in range(len(Q))))
def main():
    S, MP, O, MG = AR[0], AR[1], AR[2], float(AR[3]); F = sorted(f for f in glob.glob(MP + "/*.npz") if ".tmp" not in f)
    with ProcessPoolExecutor(J) as e: R = [r + (f,) for r, f in zip(e.map(one, F), F)]
    Q = [r for r in R if r[2].min() >= 4]; print(len(R), "sheets, %.0f cm2;" % sum(r[1] for r in R), len(Q), "with 4 windows or more in the rows' half")
    X = np.stack([r[3] for r in Q]); C = np.stack([r[4] for r in Q]); M = np.nanmean(C, 3)
    def judge(x): i = int(np.argmax(np.mean((x - M).max(2), 0))); t = np.percentile(C[:, i].max(1), 99, axis=1); b = x[:, i].argmax(1); return i, t, b, (x[:, i].max(1) > t) & (np.abs(x[:, i, 0] - x[:, i, 1]) >= .5)
    i, t, b, h = judge(X)
    with ProcessPoolExecutor(J) as e: Y = list(e.map(two, [(r[5], A[i]) for r in Q]))
    mm = np.arange(P) * .056; a, z, a3 = int(np.ceil(3.5 / .056)), int(8 / .056) + 1, int(3 / .056); G = [j for j in range(len(Q)) if Y[j][0] >= 2]
    if not G: print("no sheet with two spacing windows in its rows' half: nothing can be judged"); return
    cur = np.mean([Y[j][1][b[j]] for j in G], 0); k = int(cur[a:z].argmax()) + a; oth = np.mean([Y[j][1][1 - b[j]] for j in G], 0)[a:z].max(); ch = np.mean([Y[j][2][b[j]] for j in G], 0)[:, a:z].max(1); one_sp = cur[k] > ch.max()
    print("angle %d; lines on %d of %d (forward %d, reverse %d); spacing %.1f mm: top %.3f, other side %.3f, most by chance %.3f, %d sheets: %s" % (A[i], h.sum(), len(Q), (h & (b == 0)).sum(), (h & (b == 1)).sum(), mm[k], cur[k], oth, ch.max(), len(G), "ONE SPACING" if one_sp else "NOT one spacing"))
    near = lambda c: np.abs(mm[c[a3:z].argmax() + a3] - mm[k]) <= .6
    sp = np.array([Y[j][0] >= 2 and near(Y[j][1][b[j]]) for j in range(len(Q))]); L = np.array([lr(*y[4]) if y[3] >= 2 else np.nan for y in Y]); big = np.isfinite(L) & np.array([y[0] >= 2 for y in Y]); am = lambda side: np.where(side == 0, L, -L) >= MG
    ps = h & sp & big & am(b) & one_sp; sw = h & sp & big & am(1 - b); D = []
    for d in range(ND): _, _, bd, hd = judge(C[..., d]); s2 = np.array([Y[j][0] >= 2 and near(Y[j][2][bd[j]][d]) for j in range(len(Q))]); D.append((hd & s2 & big & am(bd)).sum())
    print("large enough for all three: %d; of them (1) lines %d, (1)+(2) %d, all three %d (forward %d, reverse %d; %.0f cm2)" % (big.sum(), (h & big).sum(), (h & sp & big).sum(), ps.sum(), (ps & (b == 0)).sum(), (ps & (b == 1)).sum(), sum(Q[j][1] for j in np.flatnonzero(ps))))
    print("by chance: shifted strips %.2f sheets on average, most %d in %d draws; sides swapped: %d" % (np.mean(D), max(D), ND, sw.sum()))
    open(O, "w", newline="\n").write("sheet\ty\tcm2\twindows\tfwd\trev\tchance99\tside\tlines\tspacing_ok\town_mm\tshare_fwd\tshare_rev\tlog2\n" + "".join("%s\t0\t%.2f\t%d\t%.3f\t%.3f\t%.3f\t%s\t%s\t%d\t%.1f\t%.4f\t%.4f\t%.2f\n" % (Q[j][0], Q[j][1], Q[j][2][i], *X[j, i], t[j], ("fwd", "rev")[b[j]] if ps[j] else "none", ("fwd", "rev")[b[j]] if h[j] else "none", sp[j], mm[Y[j][1][b[j]][a3:z].argmax() + a3] if Y[j][0] else np.nan, *Y[j][4], L[j]) for j in range(len(Q))))
if __name__ == "__main__": margin() if CAL else second() if "--second" in AR else main()
