"""judges.py FIB.npz LAB.npz UMB.txt HM1.npz HM2.npz V2POLAR.npz [z0,y0,x0,z1,y1,x1]: beside gap.py (docs/fibre.md, step 2; written after its figures were read)
(a) where both judges see a line: the share of true slips and each judge's false alarms, if the two err independently and both see every true slip; (b) the share of version 2's trusted ground with five lines over a gap"""
import sys, os, numpy as np
V2 = sys.argv.pop(6); BOX = [int(v) for v in sys.argv.pop(6).split(",")] if len(sys.argv) > 6 else None; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gap.py")).read(); exec(src[:src.index('for f in "HV":')])   # gap.py's rims and judges, without its tables
def two(hw, vw):   # hand wrong, version 2 wrong
    a = (vw & ~hw).sum() / max((~hw).sum(), 1); both = (vw & hw).mean(); H = hw.mean(); s = both
    for _ in range(50): b = (H - s) / (1 - s); s = both - (1 - s) * a * b
    return s, a, (H - s) / (1 - s)
for f in "HV":
    for G in (1, 2.5, 5, 10, 20):
        g = ga(G); a = np.nonzero((fs[:-g] == f) & inl[:-g] & inl[g:] & (cid[S0[:-g]] == cid[S0[g:] + W - 1]))[0]; o = []
        for w in (0, 1):
            h = hand(a, a + g, G, w); k = np.isfinite(h) & np.isfinite(A[a]) & np.isfinite(A[a + g]); o.append((h[k] == 0, abs(A[a + g] - A[a])[k] >= .5, blk[S0[a[k]]], abs(SH[w][0][a + g] - SH[w][0][a])[k] / SH[w][1][a][k]))
        hw, vw, b, mv = (np.concatenate(q) for q in zip(*o))
        if len(hw) < 200: print(f, G, "few", len(hw)); continue
        u, i = np.unique(b, return_inverse=True); ix = [np.nonzero(i == j)[0] for j in range(len(u))]; r = np.array([two(hw[q], vw[q]) for q in (np.concatenate([ix[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(200))]); m = two(hw, vw); e = r.std(0)
        print(f"{f} {G} mm: {len(hw)} rims; true slips {m[0]:.3f} +- {e[0]:.3f}; false alarms: version 2 {m[1]:.3f} +- {e[1]:.3f}, hand {m[2]:.3f} +- {e[2]:.3f}; movement in spacings where version 2 says right, 50 75 90 95 %: {np.percentile(mv[~vw], [50, 75, 90, 95]).round(2)}", flush=True)
# (b) ground: random places on version 2's trusted surface, by area; the lines of a family on that turn within 2.5 mm that run on over the 10 mm to one side (drawn at random)
Z = np.load(V2); R, T, z0 = Z["R"], Z["T"], float(Z["z0"]); ok = np.isfinite(R) & (T == 2); w = np.where(ok, R, 0).astype("f8").ravel(); 
if BOX:   # only the surface inside a box
    gz = z0 + 5 * np.arange(R.shape[1])[None, :, None]; ga_ = (np.arange(1024) * TAU / 1024)[None, None]; RR0 = np.where(ok, R, 0); yy = np.interp(gz, U[:, 0], U[:, 1]) + RR0 * np.sin(ga_); xx = np.interp(gz, U[:, 0], U[:, 2]) + RR0 * np.cos(ga_); w = np.where((gz > BOX[0]) & (gz < BOX[3]) & (yy > BOX[1]) & (yy < BOX[4]) & (xx > BOX[2]) & (xx < BOX[5]), RR0, 0).astype("f8").ravel(); del yy, xx, RR0
j = np.searchsorted(np.cumsum(w), rng.random(6000) * w.sum()); t, zi, ai = np.unravel_index(j, ok.shape); r = R[t, zi, ai]; z = z0 + 5 * zi; an = ai * TAU / 1024
X = np.stack([z, np.interp(z, U[:, 0], U[:, 1]) + r * np.sin(an), np.interp(z, U[:, 0], U[:, 2]) + r * np.cos(an)], 1); gb = (z // 256).astype(int) * 4 + (ai // 256); MID = P[S0 + W // 2]; TH = th[S0 + W // 2]; own = A - br[S0]; print("places", len(X), "trusted share of the surface", round(float(ok.sum() / np.isfinite(R).sum()), 3))
for f, dep in (("H", .026), ("V", .34)):
    I = np.nonzero((fs == f) & inl & np.isfinite(own))[0]; tree = cKDTree(MID[I]); ax = np.stack([np.zeros(len(X)), np.cos(an), -np.sin(an)], 1) if f == "H" else np.tile([1., 0, 0], (len(X), 1)); ax *= rng.choice([-1, 1], len(X))[:, None]
    for G in (5, 10, 20):
        g = ga(G); c = np.zeros((len(X), 2), int)
        for q in range(len(X)):
            i = I[tree.query_ball_point(X[q], 2.5 * MM)]
            if not len(i): continue
            i = i[abs(own[i] - t[q] - dep - np.rint(TH[i] - an[q] / TAU)) < .5]
            if not len(i): continue
            u = P[S0[i] + W - 1] - P[S0[i]]; e = i + g * np.where((u * ax[q]).sum(1) > 0, 1, -1); k = (e >= 0) & (e < len(S0)); i, e = i[k], e[k]; k = (cid[S0[e]] == cid[S0[i]]) & inl[e]; c[q] = len(np.unique(cid[S0[i[k]]])), len(np.unique(cid[S0[i[k & np.isfinite(A[e])]]]))
        print(f"{f} {G} mm: places with five lines that reach over {say(c[:, 0] >= 5, gb)}, with five whose far rim is on known ground too {say(c[:, 1] >= 5, gb)}; one line {np.mean(c[:, 0] >= 1):.3f}, three {np.mean(c[:, 0] >= 3):.3f}", flush=True)
