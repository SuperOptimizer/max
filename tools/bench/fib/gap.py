"""gap.py FIB.npz LAB.npz UMB.txt HM1.npz HM2.npz [N 3000]: can long traced fibres carry a turn number over a gap? (docs/fibre.md, step 2; PHerc0332)
Rims of 1 mm (17 points) on either side of 5, 10, 20 mm. LAB: label.py's numbers on version 2 and in the published field; HM: handmap.py's distances from the hand-followed sheets"""
import sys, numpy as np
from scipy.spatial import cKDTree
FB, LB, UM = sys.argv[1:4]; HM = sys.argv[4:6]; N = int(sys.argv[6]) if len(sys.argv) > 6 else 3000; rng = np.random.default_rng(332); TAU = 2 * np.pi; MM = 1000 / 9.596; W = 17; ST = 3; GP = {1: 18, 2.5: 45, 5: 87, 10: 174, 20: 348}
F = np.load(FB); P, off = F["pts"], F["off"]; nl = len(off) - 1; cid = np.repeat(np.arange(nl), np.diff(off)).astype("i4"); fam = F["fam"]; L = np.load(LB); U = np.loadtxt(UM); ph, br, tr, sp = L["ph"], L["br"], L["tr"], L["sp"]; pf, pd = L["pf"], L["pd"]
cy, cx = (np.interp(P[:, 0], U[:, 0], U[:, c]) for c in (1, 2)); th = (np.arctan2(P[:, 1] - cy, P[:, 2] - cx) % TAU / TAU).astype("f4"); blk = (P[:, 0] // 256).astype(int) * 4 + (th * 4).astype(int) % 4
n = len(P); S0 = np.arange(0, n - W, ST); inl = cid[S0] == cid[S0 + W - 1]   # rims: windows of W points that begin at every third point
def rims(v, good):   # middle value of each rim and whether .8 of it is known
    m = np.full(len(S0), np.nan, "f4"); k = np.zeros(len(S0), "f4"); v = np.where(good, v, np.nan).astype("f4")
    for a in range(0, len(S0), 400000):
        i = S0[a:a + 400000]; w = v[i[:, None] + np.arange(W)]; w.sort(1); c = np.isfinite(w).sum(1); k[a:a + len(i)] = c / W; q = np.arange(len(i)); m[a:a + len(i)] = np.where(c > 0, (w[q, ((c - 1) // 2).clip(0)] + w[q, (c // 2).clip(0, W - 1)]) / 2, np.nan)
    m[~inl | (k < .8)] = np.nan; return m
A = rims(ph + br, np.isfinite(ph) & (tr == 2)); B = rims(pf + br, np.isfinite(pf) & (pd <= 5)); K = np.r_[0, np.cumsum(np.isfinite(ph) & (tr == 2))]
# the hand-followed sheets: distance in spacings, and the place on the mesh
s_ = np.where(np.isfinite(sp), sp, 14.6).clip(8, 25); SH = []
for f in HM:   # each sheet by itself: where both cover one turn a line must not change from one mesh to the other
    H = np.load(f); m = H["m"]; g = np.isfinite(H["d"]); DH = np.full(n, np.nan, "f4"); DH[m[g]] = H["d"][g]; ND = np.isfinite(DH); MR = np.zeros(n, "f4"); MC = MR.copy(); MR[m], MC[m] = H["rc"][:, 0], H["rc"][:, 1]; SH.append((rims(DH, ND), rims(s_, ND), rims(MR, ND), rims(MC, ND)))
def err(v, b): u, h = np.unique(b, return_inverse=True); c = np.bincount(h); z = np.bincount(h, v); w = rng.integers(0, len(u), (500, len(u))); return (z[w].sum(1) / c[w].sum(1)).std(), len(u)
def say(v, b): v = np.asarray(v, float); return f"{v.mean():.3f} +- {err(v, np.asarray(b))[0]:.3f} ({len(v)} in {len(np.unique(b))} blocks)" if len(v) > 20 else f"{len(v)} only"
ga = lambda G: (W + GP[G] + 1) // ST   # rims apart, in steps of S0
def hand(a, b, G, w):   # near rims a, far rims b, sheet w: 1 still on it, 0 not, nan not to be told
    C, RS, RR, RC = SH[w]; o = np.full(len(a), np.nan); on = (abs(C[a]) < .5 * RS[a]) & np.isfinite(C[b]); D = np.hypot(RR[b] - RR[a], RC[b] - RC[a]) * 16.2; same = D < (GP[G] + W) * 6 * 1.05 + 130; o[on] = ((abs(C[b] - C[a]) < .5 * (RS[a] + RS[b]) / 2) & same)[on]; return o
print(f"{n} points; rims known on version 2 {np.isfinite(A).mean():.3f}, published {np.isfinite(B).mean():.3f}, near a hand sheet {np.mean([np.isfinite(q[0]).mean() for q in SH]):.3f}", flush=True); fs = fam[cid[S0]]
for f in "HV":
    for G in GP:
        g = ga(G); a = np.nonzero((fs[:-g] == f) & inl[:-g] & inl[g:] & (cid[S0[:-g]] == cid[S0[g:] + W - 1]))[0]; a = a[rng.random(len(a)) < min(1, 6e5 / max(len(a), 1))]; b = a + g; ins = (K[S0[b]] - K[S0[a] + W]) / (S0[b] - S0[a] - W); bl = blk[S0[a]]; two = np.isfinite(A[a]) & np.isfinite(A[b]); r = abs(A[b] - A[a]) < .5; pb = np.isfinite(B[a]) & np.isfinite(B[b]); rp = abs(B[b] - B[a]) < .5; cut, dou = two & (ins >= .8), two & (ins < .5)
        h, HA, HI, HB, HR, HT = (np.concatenate(q) for q in zip(*[(o[k], a[k], ins[k], bl[k], r[k], two[k]) for o in [hand(a, b, G, w) for w in (0, 1)] for k in [np.isfinite(o)]]))
        print(f"{f} {G} mm, one line | hand: {say(h, HB)}, inside doubtful in version 2: {say(h[HI < .5], HB[HI < .5])} | version 2: {say(r[cut], bl[cut])}, inside doubtful: {say(r[dou], bl[dou])} | published: {say(rp[pb], bl[pb])}")
        k1, k0 = HT & (h == 1), HT & (h == 0); print(f"      where the hand sheet says right, version 2 says so too: {say(HR[k1], HB[k1])}; where it says wrong: {say(HR[k0], HB[k0])}", flush=True)
# bundles, neighbours
MID = P[S0 + W // 2]; TH = th[S0 + W // 2]
def bundle(q, G, dr, truth, w=0):   # rim q, direction dr: the votes of all lines of the family that begin within 2.5 mm on the same turn (or the same hand sheet) and reach the far rim
    g = ga(G); near = I[tree.query_ball_point(MID[q], 2.5 * MM)]; X = A if truth == "v2" else SH[w][0]
    near = near[np.isfinite(X[near])]
    if truth == "v2": near = near[abs(ph_(near) - ph_(q) - np.rint(TH[near] - TH[q])) < .5]
    else: C, RS, RR, RC = SH[w]; near = near[(abs(C[near]) < .5 * RS[near]) & (np.hypot(RR[near] - RR[q], RC[near] - RC[q]) * 16.2 < 2.5 * MM * 1.3)]
    if not len(near): return near, near
    d2 = ((MID[near] - MID[q]) ** 2).sum(1); o = np.argsort(d2); l, u = np.unique(cid[S0[near[o]]], return_index=True); p = near[o][u]; D = MID[q + dr * g] - MID[q]; t = MID[np.minimum(p + 3, len(S0) - 1)] - MID[np.maximum(p - 3, 0)]; e = p + g * np.where(t @ D > 0, 1, -1); ok = (e >= 0) & (e < len(S0)); p, e = p[ok], e[ok]; ok = (cid[S0[e]] == cid[S0[p]]) & inl[e]; return p[ok], e[ok]
ph_ = lambda i: A[i] - br[S0[i]]   # a rim's own number (its line's branches taken off)
for f in "HV":
    I = np.nonzero((fs == f) & inl)[0][::2]; tree = cKDTree(MID[I])
    for G in (5, 10, 20):
        g = ga(G); base = np.nonzero((fs == f) & inl)[0]; base = base[(base >= g) & (base < len(S0) - g)]
        for truth in ("hand", "v2"):
            seen = base[np.isfinite(SH[0][0][base]) | np.isfinite(SH[1][0][base])] if truth == "hand" else base[np.isfinite(A[base])]; rec = []; nb = []; pair = []
            for q in rng.permutation(seen)[:60 * N]:
                if len(rec) >= N: break
                dr = 1 if rng.random() < .5 else -1; e0 = q + dr * g
                if not (inl[e0] and cid[S0[e0]] == cid[S0[q]]): continue
                lo, hi = min(q, e0), max(q, e0); ins = (K[S0[hi]] - K[S0[lo] + W]) / (S0[hi] - S0[lo] - W)
                if truth == "hand":
                    w = [w for w in (0, 1) if np.isfinite(hand(np.array([q]), np.array([e0]), G, w)[0])]
                    if not w: continue
                    w = w[rng.integers(len(w))]; C, RS = SH[w][:2]; p, e = bundle(q, G, dr, truth, w); h = hand(p, e, G, w); k = np.isfinite(h); v = np.where(h[k] == 1, 0, np.rint((C[e] - C[p])[k] / RS[p][k]) + 100 * (abs(C[e] - C[p])[k] < .5 * RS[p][k])).astype(int); p, e = p[k], e[k]
                else:
                    if not np.isfinite(A[e0]) or .5 <= ins < .8: continue
                    p, e = bundle(q, G, dr, truth); k = np.isfinite(A[e]); p, e = p[k], e[k]; v = np.rint(A[e] - A[p]).astype(int)
                me = cid[S0[p]] == cid[S0[q]]
                if not me.any(): continue
                u, c = np.unique(v, return_counts=True); top = c.max(); win = u[c == top]; win = win[0] if len(win) == 1 else (win[win != 0][0]); rec.append((len(v), win == 0, top / len(v), ins, blk[S0[q]], v[me][0] == 0, win))
                d = np.linalg.norm(MID[p] - MID[q], axis=1); d[me] = 1e9
                if len(d) > 1 and d.min() < MM:
                    j = d.argmin(); nb.append((v[me][0] != 0, v[j] != 0, blk[S0[q]]))
                    if truth == "v2" and np.linalg.norm(MID[e[j]] - MID[e0]) < 1.5 * MM: pair.append((abs(ph_(e[j]) - ph_(e0) - np.rint(TH[e[j]] - TH[e0])) >= .5, blk[S0[q]]))
            if len(rec) < 20: print(f"{f} {G} mm, {truth}: {len(rec)} gaps only"); continue
            R = np.array(rec, float); five = R[:, 0] >= 5; parts = [("all", np.ones(len(R), bool))] if truth == "hand" else [("cut", R[:, 3] >= .8)]; parts.append(("inside doubtful", R[:, 3] < .5))
            for nm, m in parts:
                k = m & five; print(f"{f} {G} mm, {truth}, {nm}: gaps {m.sum()}, with five lines {five[m].mean() if m.any() else 0:.2f}; the bundle right {say(R[k, 1], R[k, 4])}, its first line alone {say(R[k, 5], R[k, 4])}; planted turn: against {((R[k, 1] == 1) & (R[k, 2] >= .8)).mean() if k.any() else 0:.3f}, confirmed {((abs(R[k, 6]) == 1) & (R[k, 2] >= .8)).mean() / 2 if k.any() else 0:.3f}; .8 of it agree in {(R[k, 2] >= .8).mean() if k.any() else 0:.3f}, those right {say(R[k & (R[:, 2] >= .8), 1], R[k & (R[:, 2] >= .8), 4])}")
            if nb: Q = np.array(nb, float); s1 = Q[:, 0] == 1; print(f"      a line slips {Q[:, 0].mean():.3f}, its neighbour within 1 mm {Q[:, 1].mean():.3f}; the neighbour where the line slipped {say(Q[s1, 1], Q[s1, 2])}, where it did not {say(Q[~s1, 1], Q[~s1, 2])}")
            if pair: Q = np.array(pair, float); print(f"      two lines side by side at both ends, on different sheets at the far one: {say(Q[:, 0], Q[:, 1])}")
            sys.stdout.flush()
