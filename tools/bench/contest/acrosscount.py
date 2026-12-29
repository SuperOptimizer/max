"""acrosscount.py: twenty boxes in which v3's dense windows and our strip disagree (their folders: A; the cut-out scans: O): from each cell of a v3 sheet that our strip has too, step along v3's own normal to the next v3 sheet: does the strip know it, and does it count one turn on too? With the room between the two, and v3's room where strip and v3 agree"""
import os, numpy as np
from scipy import ndimage as nd
A = os.path.expanduser("~/synthrun/twenty/"); O = os.path.expanduser("~/wsmfast/contest/"); T = {}; KEEP = {}
for i, l in enumerate(open(O + "ten/lot20.at")):
    n, sc, scan, z, y, x, N = l.split(); N = int(N); h = N // 2; d3 = A + ("boxes3/" if os.path.exists(A + "boxes3/" + n) else "held3/") + n + "/"; d0 = A + ("boxes/" if os.path.exists(A + "boxes/" + n) else "held/") + n + "/"
    ct = np.fromfile(O + "ten/lot/" + n + ".u8", "u1").reshape(N, N, N)[::2, ::2, ::2][:h, :h, :h].astype("f4"); V = np.fromfile(d3 + "ph.i16", "<i2").reshape(h, h, h); S = np.fromfile(d0 + "ph.i16", "<i2").reshape(h, h, h); V = np.where(V == -32768, np.nan, V / 512.); S = np.where((S == -32768) | (np.fromfile(d0 + "see.u8", "u1").reshape(h, h, h) < 32), np.nan, S / 512.); k = np.isfinite(V) & np.isfinite(S); a, b = S[k][::3], V[k][::3]; best = None
    for sg in (1, -1):
        e = b - sg * a; hh = np.histogram(e, np.arange(np.floor(e.min()) - .05, e.max() + .2, .1)); j = hh[0].argmax()
        if best is None or hh[0][j] > best[0]: best = (hh[0][j], sg, np.median(e[abs(e - hh[1][j] - .05) < .3]))
    S = best[1] * S + best[2]; D = np.where(k, np.rint(S - V), np.nan); kv = np.isfinite(V); Vs = np.where(kv, V, 0); g = np.stack(np.gradient(np.where(kv, V, np.nan)), -1); gl = np.linalg.norm(g, axis=-1); q = np.rint(Vs); c = np.argwhere(k & (abs(Vs - q) < .12) & np.isfinite(gl) & (gl > .02) & (gl < .5)); c = c[np.random.default_rng(1).permutation(len(c))[:20000]]; I = tuple(c.T); nrm = g[I] / gl[I][:, None]; v0, d0_ = V[I], D[I]; res = np.full((len(c), 4), np.nan); done = np.zeros(len(c), bool); prev = np.zeros(len(c))
    for st in np.arange(1, 30, .5):   # out along the normal until v3's turn has grown by one, and by two
        p = np.rint(c + nrm * st).astype(int); ok = ((p >= 0) & (p < h)).all(1); p = np.clip(p, 0, h - 1); P = tuple(p.T); v = np.where(ok, V[P], np.nan); dd = np.where(ok, D[P], np.nan)
        for w in (1, 2):
            m = np.isnan(res[:, 2 * w - 2]) & (abs(v - np.rint(v0) - w) < .12); res[m, 2 * w - 2] = st; res[m, 2 * w - 1] = dd[m] - d0_[m]; res[m & np.isnan(dd), 2 * w - 1] = 99
    one = np.isfinite(res[:, 0]); s1 = res[one, 1]; r = res[one, 0] * 2 * 9.362; t = {"on": (s1 == 0).mean(), "strip has not the next sheet": (s1 == 99).mean(), "same number twice": (s1 == -1).mean(), "a number left out": (s1 == 1).mean()}
    two = one & np.isfinite(res[:, 2]) & (res[:, 1] == 99) & (res[:, 3] != 99); s2 = res[two, 3]; m0, m1 = res[two & (res[:, 3] == 0), 2] * 18.72, res[two & (res[:, 3] == -1), 2] * 18.72; mid = lambda w: ct[tuple(np.clip(np.rint(c[w] + nrm[w] * res[w, 0][:, None]).astype(int), 0, h - 1).T)]; gap = lambda w, f: ct[tuple(np.clip(np.rint(c[w] + nrm[w] * (f * res[w, 0] + (1 - f) * res[w, 2])[:, None] * 1.).astype(int), 0, h - 1).T)]
    a_, b_ = two & (res[:, 3] == 0), two & (res[:, 3] == -1); own = ct[I]; print("   two on: room of both", np.round(np.percentile(m0, [25, 50, 75]) if len(m0) > 20 else [0], 0), "grey of the sheet left out", mid(a_).mean().round(0), "| one on: room of both", np.round(np.percentile(m1, [25, 50, 75]) if len(m1) > 20 else [0], 0), "grey", mid(b_).mean().round(0), "| own sheet", own.mean().round(0), "between sheets", gap(b_, .5).mean().round(0))
    if b_.sum() > 50: KEEP[n] = np.c_[c[b_], nrm[b_], res[b_][:, [0, 2]]]
    T.setdefault(sc, []).append([t["on"], t["strip has not the next sheet"], t["same number twice"], t["a number left out"], np.median(r[s1 == 0]) if (s1 == 0).sum() > 50 else np.nan, np.median(r[s1 == -1]) if (s1 == -1).sum() > 50 else np.nan, np.median(r[s1 == 1]) if (s1 == 1).sum() > 50 else np.nan, (s2 == 0).mean(), (s2 == -1).mean(), (s2 <= -2).mean(), (s2 >= 1).mean(), two.sum()]); print(i + 1, sc, n, " ".join(f"{a}" if b > 10 else f"{b:.3f}" for a, b in zip([f"{x:.0f}" for x in T[sc][-1]], T[sc][-1])), flush=True)
print("columns: next v3 sheet: strip goes on by one | strip has it not | strip gives it the same number | strip leaves a number out | um between the two sheets: agreeing, same number, number left out | over a sheet the strip has not: strip counts two on | one on | none on | three on and more | cases")
for s, v in T.items(): print(s, np.round(np.nanmean(v, 0), 3))

np.savez(O + "ten/across20.npz", **KEEP)
