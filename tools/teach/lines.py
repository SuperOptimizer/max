"""lines.py SHEETS MAPS OUT.tsv: does a fragment show lines of writing, and on which side of its sheets? The rule, written down 2026-12-25 before the evenly spread samples were read:
  Score: the three nets' maps as in rowscore.py, blurred by .8 mm (keeps lines about 5 mm apart, takes fibres out), turned by nine angles (-40 to 40 by 10); in windows of 12 x 12 mm (step 6, 60% papyrus) log2 of the variance of the row means over that of the column means; a sheet's score is the mean over
  its windows. Sheets with fewer than 8 windows are not judged.
  Chance: the same windows cut into upright strips 3 mm wide, each shifted up or down by a random amount (the column means stay, the blobs stay, only what lines up across the strips goes), 200 draws, each scored the same way.
  A fragment has one angle: the one where the mean over its judged sheets of (better side's score less that sheet's chance mean) is largest. For a chance draw the angle is chosen anew in the same way.
  A sheet HAS LINES on a side if there, at the fragment's angle, it is over the 99th percentile of its chance for the best of both sides, and .5 or more over the other side.
  A fragment is WITH LINES if (1) a third or more of its judged sheets, and at least 4, have lines; (2) that share is over what every chance draw gives; (3) of the sheets with lines at least 90% fit a stack that turns at most once from one side to the other. All three, or it is not.
  What it cannot tell: broad bands of fibres 4 to 7 mm apart across the sheet from writing. OUT: sheet, depth, cm2, windows, forward, reverse, 99th percentile of chance, side."""
import glob, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
S, MP, O = sys.argv[1:4]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage as ndi
import tifffile, rowscore as rs
A = list(range(-40, 41, 10)); W = rs.W; LOW = .8 / .056; NS = 4; ND = 200; w = W // NS
def one(k):
    q = np.load(f"{MP}/{k}.npz"); area = float((q["st"] > 0).sum() * (9.362e-4) ** 2); ok = rs.dn((q["st"] > 0).astype(np.float32)) > .9; N = np.zeros(len(A), int); R = np.full((len(A), 2), np.nan); C = np.full((len(A), 2, ND), np.nan); rng = np.random.default_rng(int(k[1:]) + 1)
    if ok.sum() < 5000: return k, area, N, R, C
    B = np.maximum(ndi.gaussian_filter(ok.astype(np.float32), LOW), .3); T = [ndi.gaussian_filter(np.where(ok, (rs.nm(rs.dn(q["st" + s].astype(np.float32)), ok) + rs.nm(rs.dn(q["v3" + s].astype(np.float32) + q["v4" + s]), ok)) / 2, 0), LOW) / B for s in ("", "r")]
    for i, a in enumerate(A):
        K = ndi.rotate(ok.astype(np.float32), a, order=1) > .9; U = [np.where(K, ndi.rotate(np.where(ok, t, 0), a, order=1), 0) for t in T]; H, L = K.shape; r, c = [], []
        for y in range(0, max(H - W // 2, 1), W // 2):
            for x in range(0, max(L - W // 2, 1), W // 2):
                m = np.zeros((W, W), np.float32); e = K[y:y + W, x:x + W]; m[:e.shape[0], :e.shape[1]] = e
                if m.sum() < .6 * W * W: continue
                n0 = m[:, :NS * w].reshape(W, NS, w).sum(2); v = []; g = m.sum(0); gc = g > W * .4; sh = rng.integers(0, W, (ND, NS)); ix = (np.arange(W)[None, :, None] + sh[:, None]) % W; nd = n0[ix, np.arange(NS)].sum(2); z = []
                for u in U:
                    p = np.zeros((W, W), np.float32); p[:e.shape[0], :e.shape[1]] = u[y:y + W, x:x + W]; col = max(np.var(p.sum(0)[gc] / g[gc]), 1e-6); s0 = p[:, :NS * w].reshape(W, NS, w).sum(2)
                    f = lambda s, n: np.where(n > W * .4, s / np.maximum(n, 1), np.nan)
                    v.append(np.log2(max(np.nanvar(f(s0.sum(1), n0.sum(1))), 1e-6) / col)); z.append(np.log2(np.maximum(np.nanvar(f(s0[ix, np.arange(NS)].sum(2), nd), axis=1), 1e-6) / col))
                r.append(v); c.append(z)
        N[i] = len(r)
        if r: R[i] = np.mean(r, 0); C[i] = np.mean(c, 0)
    return k, area, N, R, C
def turns(s):  # least share of sheets, in order of depth, that a stack turning once at most leaves out
    s = np.array(s); return min([np.sum(s[:i] != a) + np.sum(s[i:] != -a) for a in (1, -1) for i in range(len(s) + 1)], default=0) / max(len(s), 1)
if __name__ == "__main__":
    F = sorted(os.path.basename(f)[:-4] for f in glob.glob(MP + "/*.npz") if ".tmp" not in f)
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "10"))) as e: R = list(e.map(one, F))
    def dep(k): y = tifffile.imread(f"{S}/{k}/y.tif")[::8, ::8]; return float(y[y >= 0].mean())
    J = sorted([(dep(r[0]), *r) for r in R if r[2].min() >= 8], key=lambda r: r[0]); print(len(F), "sheets read,", len(J), "judged (8 windows or more)")
    if not J: raise SystemExit
    X = np.stack([j[4] for j in J]); C = np.stack([j[5] for j in J]); M = np.nanmean(C, 3)  # sheet, angle, side(, draw)
    def judge(x):  # sheet, angle, side
        i = int(np.argmax(np.mean((x - M).max(2), 0))); t = np.percentile(C[:, i].max(1), 99, axis=1); b = x[:, i].argmax(1); h = (x[:, i].max(1) > t) & (np.abs(x[:, i, 0] - x[:, i, 1]) >= .5); return i, t, np.where(h, np.where(b == 0, 1, -1), 0)
    i, t, s = judge(X); Q = np.array([np.mean(judge(C[..., d])[2] != 0) for d in range(ND)]); n = int((s != 0).sum()); bad = turns(s[s != 0]); ok = n >= 4 and n / len(J) >= 1 / 3 and n / len(J) > Q.max() and bad <= .1
    print("angle %d; sheets with lines %d of %d (%.2f): forward %d, reverse %d; chance: mean %.3f, most %.3f; left out by one turn %.2f" % (A[i], n, len(J), n / len(J), (s == 1).sum(), (s == -1).sum(), Q.mean(), Q.max(), bad)); print("mean over sheets by angle, forward and reverse, less chance:", " ".join("%d:%.2f/%.2f" % (a, *np.mean(X[:, q] - M[:, q], 0)) for q, a in enumerate(A)))
    print("WITH LINES" if ok else "NOT with lines")
    open(O, "w", newline="\n").write("sheet\ty\tcm2\twindows\tfwd\trev\tchance99\tside\n" + "".join("%s\t%.0f\t%.2f\t%d\t%.3f\t%.3f\t%.3f\t%s\n" % (j[1], j[0], j[2], j[3][i], *X[q, i], t[q], {1: "fwd", -1: "rev", 0: "none"}[int(s[q])]) for q, j in enumerate(J)))
